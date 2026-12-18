#include "rolling_bonxai/transition_manager.hpp"

namespace RollingBonxai
{

TransitionManager::TransitionManager(double hyst_ratio, ChunkCoordinateSystem& csys)
    : hyst_ratio_(hyst_ratio)
    , csys_(csys)
{
    // Clamp hysteresis ratio to valid range [0.01, 1.0]
    // Values outside this range are either too sensitive or too large to be useful
    hyst_ratio_ = std::clamp(hyst_ratio, 0.01, 1.0);
    
    // Preload ratio for V3 predictive loading (not used in V2)
    // Set to 50% larger than hysteresis to trigger preloading before hysteresis zone
    preload_ratio_ = 1.5 * hyst_ratio_;
}

bool TransitionManager::shouldTriggerTransition(const TransitionManagerContext& context)
{
    // === INITIALIZATION (First Update) ===
    if (!initialized_) {
        initialized_ = true;
        updateEgoState(context);

        // Determine starting chunk from robot's initial position
        ChunkCoord initial_chunk = csys_.positionToChunkCoordinate(ego_position_);
        
        // Set this as both reference and previous
        setRefChunkCoord(initial_chunk);
        setPrevChunkCoord(initial_chunk);

        // Compute initial state (typically STABLE_SOURCE if spawned at chunk center)
        TransitionState initial_state = computeStateIfSameChunk(context, initial_chunk);

        // Initialize state machine
        setRefTransitionState(initial_state);
        setPrevTransitionState(TransitionState::UNINITIALIZED);

        // Return true to trigger initial chunk loading
        return true;
    }

    // === UPDATE EGO STATE ===
    updateEgoState(context);

    // Get current geometric chunk coordinate (where robot actually is)
    ChunkCoord current_chunk_coord = csys_.positionToChunkCoordinate(ego_position_);

    // === CHUNK JUMP DETECTION ===
    // If robot jumped multiple chunks (teleportation), bypass hysteresis
    if (detectChunkJump(context)) {
        // Update reference immediately and trigger I/O
        setPrevChunkCoord(reference_chunk_coord_);
        setRefChunkCoord(current_chunk_coord);
        
        setPrevTransitionState(reference_t_state_);
        setRefTransitionState(TransitionState::STABLE_SOURCE);
        
        return true;
    }

    // === STATE COMPUTATION ===
    // Determine if robot is in same chunk as reference or has moved to neighbor
    bool in_same_chunk = (current_chunk_coord == reference_chunk_coord_);

    // Compute new state based on position. A neighbouring chunk is judged one axis at a time: an axis moves the
    // reference as soon as the robot is deeper than the hysteresis zone on THAT axis. (Requiring depth on all
    // differing axes at once stalls the window when one axis creeps, e.g. a slope across a z face while driving
    // along x and y: the reference stayed behind and the window no longer covered the sensor range.)
    ChunkCoord next_ref = reference_chunk_coord_;
    TransitionState new_state;
    if (in_same_chunk) {
        new_state = computeStateIfSameChunk(context, current_chunk_coord);
    } else {
        const double zone = csys_.getChunkSize() * hyst_ratio_;
        const ChunkCoord diff = current_chunk_coord - reference_chunk_coord_;
        new_state = TransitionState::HYSTERESIS_NEXT;
        for (int axis = 0; axis < 3; ++axis) {
            const int32_t d = axis == 0 ? diff.x : axis == 1 ? diff.y : diff.z;
            if (d == 0) { continue; }
            ChunkCoord one_axis = reference_chunk_coord_;
            (axis == 0 ? one_axis.x : axis == 1 ? one_axis.y : one_axis.z) += d;
            if (calculateBoundaryPenetration(context, reference_chunk_coord_, one_axis) >= zone) {
                (axis == 0 ? next_ref.x : axis == 1 ? next_ref.y : next_ref.z) += d;
                new_state = TransitionState::STABLE_NEXT;
            }
        }
    }

    // Sanity check: should never go back to UNINITIALIZED
    if (new_state == TransitionState::UNINITIALIZED) {
        throw std::runtime_error("TransitionManager: State cannot return to UNINITIALIZED after initialization!");
    }

    // === SAME CHUNK CASE ===
    if (in_same_chunk) {
        // Robot still in reference chunk, just update state
        // No transition possible, no I/O needed
        setPrevTransitionState(reference_t_state_);
        setRefTransitionState(new_state);
        
        return false;
    }

    // === DIFFERENT CHUNK CASE (Robot in neighboring chunk) ===
    // Update state tracking
    setPrevTransitionState(reference_t_state_);
    setRefTransitionState(new_state);

    // Check if transition should be confirmed
    if (reference_t_state_ == TransitionState::STABLE_NEXT) {
        // Robot has penetrated far enough into next chunk
        // Confirm the transition and trigger I/O
        
        // Update chunk tracking
        setPrevChunkCoord(reference_chunk_coord_);
        setRefChunkCoord(next_ref);

        // Reset state to STABLE_SOURCE in the new chunk
        setPrevTransitionState(reference_t_state_);
        setRefTransitionState(TransitionState::STABLE_SOURCE);

        // Trigger I/O: load new neighborhood, evict old chunks
        return true;
    }

    // Still in HYSTERESIS_NEXT state - waiting for confirmation
    // No I/O triggered yet
    return false;
}

double TransitionManager::calculateBoundaryPenetration(
    const TransitionManagerContext& context,
    const ChunkCoord& reference_chunk,
    const ChunkCoord& next_chunk) const
{
    const double chunk_size = csys_.getChunkSize();
    const double half_chunk = chunk_size / 2.0;

    // Get center positions of both chunks
    Position3D source_center = csys_.chunkToPositionCoordinate(reference_chunk);

    // Determine which axes changed between chunks
    ChunkCoord diff = next_chunk - reference_chunk;

    // Track minimum penetration across all changing axes
    // For edge/corner transitions, robot must exceed threshold on ALL axes
    double min_penetration = std::numeric_limits<double>::max();

    // Reference to robot position for clarity
    const auto& robot_pos = context.ego_position;

    // Check each axis that changed
    for (int axis = 0; axis < 3; ++axis) {
        int delta = 0;
        double robot_coord = 0.0;
        double source_coord = 0.0;

        // Extract axis-specific values
        switch (axis) {
            case 0:  // X axis
                delta = diff.x;
                robot_coord = robot_pos.x();
                source_coord = source_center.x();
                break;
            case 1:  // Y axis
                delta = diff.y;
                robot_coord = robot_pos.y();
                source_coord = source_center.y();
                break;
            case 2:  // Z axis
                delta = diff.z;
                robot_coord = robot_pos.z();
                source_coord = source_center.z();
                break;
        }

        // Only calculate penetration for axes that changed
        if (delta != 0) {
            // Calculate position of shared boundary on this axis
            // delta is +1 or -1 indicating direction of transition
            double boundary_pos = source_coord + (delta * half_chunk);

            // Penetration is absolute distance from robot to boundary
            // This works for both positive and negative transitions
            double penetration = std::abs(robot_coord - boundary_pos);

            // For multi-axis transitions (edge/corner), take minimum
            // Robot must exceed threshold on ALL changing axes
            min_penetration = std::min(min_penetration, penetration);
        }
    }

    return min_penetration;
}

TransitionState TransitionManager::computeStateIfSameChunk(
    const TransitionManagerContext& context,
    const ChunkCoord& chunk_coord)
{
    const double chunk_size = csys_.getChunkSize();
    const double hysteresis_zone = chunk_size * hyst_ratio_;

    // Calculate minimum distance to any boundary of current chunk
    double dist_to_boundary = csys_.distanceToBoundary(context.ego_position, chunk_coord);

    // Determine state based on proximity to boundary
    if (dist_to_boundary >= hysteresis_zone) {
        // Far from any boundary - stable operation
        return TransitionState::STABLE_SOURCE;
    }
    else if (dist_to_boundary >= 0 && dist_to_boundary < hysteresis_zone){
        // Close to boundary but still inside chunk
        return TransitionState::HYSTERESIS_SOURCE;
    }
    else {
        // Should never happen (negative distance means outside chunk)
        // This is a logic error in the calling code
        return TransitionState::UNINITIALIZED;
    }
}

TransitionState TransitionManager::computeStateIfNextChunk(
    const TransitionManagerContext& context,
    const ChunkCoord& chunk_coord)
{
    const double chunk_size = csys_.getChunkSize();
    const double hysteresis_zone = chunk_size * hyst_ratio_;

    // Calculate penetration depth into next chunk from shared boundary
    double penetration = calculateBoundaryPenetration(
        context,
        reference_chunk_coord_,  // Source chunk (where we came from)
        chunk_coord              // Next chunk (where we are geometrically)
    );

    // Determine state based on penetration depth
    if (penetration < hysteresis_zone) {
        // Not deep enough into next chunk yet - wait for confirmation
        return TransitionState::HYSTERESIS_NEXT;
    }
    else {
        // Penetrated far enough - confirm transition
        return TransitionState::STABLE_NEXT;
    }
}

void TransitionManager::updateEgoState(const TransitionManagerContext& context)
{
    ego_position_ = context.ego_position;
    ego_velocity_ = context.ego_velocity;
}

void TransitionManager::setRefChunkCoord(const ChunkCoord& coord)
{
    reference_chunk_coord_ = coord;
}

void TransitionManager::setPrevChunkCoord(const ChunkCoord& coord)
{
    previous_chunk_coord_ = coord;
}

void TransitionManager::setRefTransitionState(const TransitionState& state)
{
    reference_t_state_ = state;
}

void TransitionManager::setPrevTransitionState(const TransitionState& state)
{
    previous_t_state_ = state;
}

bool TransitionManager::detectChunkJump(const TransitionManagerContext& context) const
{
    // Compute chunk coordinate from current position
    ChunkCoord coord = csys_.positionToChunkCoordinate(context.ego_position);

    // Calculate Chebyshev distance (max absolute difference across all axes)
    ChunkCoord diff = coord - reference_chunk_coord_;
    uint32_t max_diff = std::max({
        static_cast<uint32_t>(std::abs(diff.x)),
        static_cast<uint32_t>(std::abs(diff.y)),
        static_cast<uint32_t>(std::abs(diff.z))
    });

    // Consider it a jump if moved more than 1 chunk in any direction
    // This handles teleportation, respawns, and large odometry corrections
    return max_diff > 1;
}

TransitionState TransitionManager::getRefTransitionState() const
{
    return reference_t_state_;
}

TransitionState TransitionManager::getPrevTransitionState() const
{
    return previous_t_state_;
}

ChunkCoord TransitionManager::getRefChunkCoord() const
{
    return reference_chunk_coord_;
}

ChunkCoord TransitionManager::getPrevChunkCoord() const
{
    return previous_chunk_coord_;
}

double TransitionManager::getHysteresisRatio() const
{
    return hyst_ratio_;
}

} // namespace RollingBonxai