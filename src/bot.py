import numpy as np
import math
import random

from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
from rlbot.messages.flat.QuickChatSelection import QuickChatSelection
from rlbot.utils.structures.game_data_struct import GameTickPacket

from util.ball_prediction_analysis import find_slice_at_time
from util.boost_pad_tracker import BoostPadTracker
from util.drive import steer_toward_target
from util.sequence import Sequence, ControlStep
from util.vec import Vec3


# Platinum-level kickoff sequence
KICKOFF_CONTROLS = (
    11 * 4 * [SimpleControllerState(throttle=1, boost=True)]
    + 4 * 4 * [SimpleControllerState(throttle=1, boost=True, steer=-1)]
    + 2 * 4 * [SimpleControllerState(throttle=1, jump=True, boost=True)]
    + 1 * 4 * [SimpleControllerState(throttle=1, boost=True)]
    + 1 * 4 * [SimpleControllerState(throttle=1, yaw=0.8, pitch=-0.7, jump=True, boost=True)]
    + 13 * 4 * [SimpleControllerState(throttle=1, pitch=1, boost=True)]
    + 10 * 4 * [SimpleControllerState(throttle=1, roll=1, pitch=0.5)]
)

KICKOFF_NUMPY = np.array([
    [scs.throttle, scs.steer, scs.pitch, scs.yaw, scs.roll, scs.jump, scs.boost, scs.handbrake]
    for scs in KICKOFF_CONTROLS
])

# Boost pad locations
BOOST_PADS = [
    Vec3(0, -4240, 0),
    Vec3(-1728, -4184, 0),
    Vec3(1728, -4184, 0),
    Vec3(-3072, -4096, 0),
    Vec3(3072, -4096, 0),
    Vec3(-940, -3308, 0),
    Vec3(940, -3308, 0),
    Vec3(0, -2816, 0),
    Vec3(-3584, -2484, 0),
    Vec3(3584, -2484, 0),
    Vec3(-1024, -1564, 0),
    Vec3(1024, -1564, 0),
    Vec3(-3584, 0, 0),
    Vec3(-1024, 0, 0),
    Vec3(1024, 0, 0),
    Vec3(3584, 0, 0),
    Vec3(-1024, 1564, 0),
    Vec3(1024, 1564, 0),
    Vec3(-3584, 2484, 0),
    Vec3(3584, 2484, 0),
    Vec3(0, 2816, 0),
    Vec3(-940, 3308, 0),
    Vec3(940, 3308, 0),
    Vec3(-3072, 4096, 0),
    Vec3(3072, 4096, 0),
    Vec3(-1728, 4184, 0),
    Vec3(1728, 4184, 0),
    Vec3(0, 4240, 0),
]


class MyBot(BaseAgent):

    def __init__(self, name, team, index):
        super().__init__(name, team, index)
        self.active_sequence: Sequence = None
        self.boost_pad_tracker = BoostPadTracker()
        
        # Platinum-level bot attributes
        self.tick_skip = 2
        self.ticks = 0
        self.prev_time = 0
        self.kickoff_index = -1
        self.field_info = None
        
        # Game state
        self.last_ball_pos = None
        self.last_ball_vel = None
        self.enemy_goal_pos = None
        self.friendly_goal_pos = None
        self.enemy_positions = []
        self.teammate_positions = []
        self.is_demoed = False
        self.demo_recovery_timer = 0
        self.last_action_time = 0
        
        # Boost tracking
        self.nearest_boost_pad = None
        self.boost_hunt_timer = 0
        self.low_boost = False

    def initialize_agent(self):
        self.boost_pad_tracker.initialize_boosts(self.get_field_info())
        self.field_info = self.get_field_info()
        self.ticks = self.tick_skip
        self.prev_time = 0
        
        if self.team == 0:
            self.enemy_goal_pos = Vec3(0, 5120, 0)
            self.friendly_goal_pos = Vec3(0, -5120, 0)
        else:
            self.enemy_goal_pos = Vec3(0, -5120, 0)
            self.friendly_goal_pos = Vec3(0, 5120, 0)

    def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
        """
        Platinum-level bot with advanced game sense, teamplay, and mechanics.
        """
        cur_time = packet.game_info.seconds_elapsed
        delta = cur_time - self.prev_time
        self.prev_time = cur_time
        
        ticks_elapsed = round(delta * 120)
        self.ticks += ticks_elapsed

        self.boost_pad_tracker.update_boost_status(packet)
        my_car = packet.game_cars[self.index]
        
        # Check for demo recovery
        if self.is_demoed and self.demo_recovery_timer > 0:
            self.demo_recovery_timer -= ticks_elapsed
            if self.demo_recovery_timer <= 0:
                self.is_demoed = False
                # Send quick chat about demo
                self.send_quick_chat(team_only=False, quick_chat=QuickChatSelection.Reactions_Okay)
        
        # Advanced demo detection
        if self.detect_incoming_demo(packet, my_car):
            controls = self.anti_demo_controls(my_car, controls)

        # Update enemy and teammate positions
        self.update_positions(packet)

        # Kickoff handling
        if packet.game_info.is_kickoff_pause:
            controls = self.handle_kickoff(packet, ticks_elapsed)
            if controls is not None:
                return controls
        else:
            self.kickoff_index = -1

        # Continue sequences
        if self.active_sequence is not None and not self.active_sequence.done:
            controls = self.active_sequence.tick(packet)
            if controls is not None:
                return controls

        # Gather info
        car_location = Vec3(my_car.physics.location)
        car_velocity = Vec3(my_car.physics.velocity)
        car_rotation = my_car.physics.rotation
        ball_location = Vec3(packet.game_ball.physics.location)
        ball_velocity = Vec3(packet.game_ball.physics.velocity)
        
        self.last_ball_pos = ball_location
        self.last_ball_vel = ball_velocity
        self.low_boost = my_car.boost < 30

        # Get ball prediction
        ball_prediction = self.get_ball_prediction_struct()

        # Determine if should go for boost
        if self.should_go_for_boost(my_car, ball_location, car_location):
            target_location = self.get_nearest_boost(car_location)
        else:
            # Determine role: offense or defense
            target_location = self.calculate_platinum_target(
                my_car, ball_location, ball_velocity, ball_prediction, packet, car_location
            )

        # Draw debug
        self.renderer.draw_line_3d(car_location, target_location, self.renderer.white())
        self.renderer.draw_string_3d(car_location, 1, 1, f'Speed: {car_velocity.length():.0f}', self.renderer.white())
        self.renderer.draw_string_3d(car_location, 1, 1.5, f'Boost: {my_car.boost:.0f}', self.renderer.cyan())

        # Calculate controls
        controls = SimpleControllerState()
        distance_to_target = car_location.dist(target_location)
        
        # Steering
        controls.steer = steer_toward_target(my_car, target_location)
        controls.throttle = 1.0
        
        # Boost management - Platinum level
        if distance_to_target > 2500:
            controls.boost = my_car.boost > 15
        elif distance_to_target > 1500:
            controls.boost = my_car.boost > 40
        elif distance_to_target < 300:
            controls.boost = False
        else:
            controls.boost = my_car.boost > 60 and distance_to_target > 800
        
        # Powerslide for sharp turns
        if abs(controls.steer) > 0.8 and car_velocity.length() > 600:
            controls.handbrake = True
        
        # Advanced aerial maneuvers
        if self.should_attempt_advanced_aerial(my_car, ball_location, ball_velocity, car_location):
            return self.begin_advanced_aerial_attack(packet)
        
        # Flip reset recovery
        if self.should_flip_reset(my_car):
            return self.begin_flip_reset(packet)
        
        # Ground dribbling
        if self.should_ground_dribble(my_car, ball_location, car_location):
            controls = self.ground_dribble_controls(my_car, ball_location, controls)
        
        # Wall play detection
        if abs(car_location.x) > 4000 and car_location.z > 100:
            controls = self.wall_play_controls(my_car, ball_location, controls)
        
        # Ceiling play
        if car_location.z > 1500:
            controls = self.ceiling_controls(my_car, ball_location, controls)
        
        # Anti-demo by getting back to center when vulnerable
        if self.is_under_pressure(my_car, ball_location, car_location):
            controls = self.evasion_controls(my_car, car_location, controls)

        return controls

    def update_positions(self, packet):
        """Update enemy and teammate positions for tactical awareness."""
        self.enemy_positions = []
        self.teammate_positions = []
        
        for i, car in enumerate(packet.game_cars[:packet.num_cars]):
            if i == self.index:
                continue
            pos = Vec3(car.physics.location)
            if car.team == self.team:
                self.teammate_positions.append((i, pos, car.boost))
            else:
                self.enemy_positions.append((i, pos, car.boost))

    def should_go_for_boost(self, my_car, ball_location, car_location):
        """Diamond-level boost pad decision making with team awareness."""
        if my_car.boost > 85:
            return False
        
        # Don't go for boost if ball is very close
        if car_location.dist(ball_location) < 1200:
            return False
        
        # Check if teammate is closer to boost
        nearest_boost = self.get_nearest_boost(car_location)
        if nearest_boost is not None:
            for _, teammate_pos, teammate_boost in self.teammate_positions:
                if teammate_pos.dist(nearest_boost) < car_location.dist(nearest_boost) and teammate_boost < my_car.boost:
                    return False  # Let teammate get it
        
        # Go for boost if low and far from action
        if my_car.boost < 25 and car_location.dist(ball_location) > 2000:
            return True
        
        # Go for boost in midfield situations
        if car_location.dist(ball_location) > 3000 and my_car.boost < 50:
            return True
        
        return False

    def get_nearest_boost(self, car_location):
        """Find nearest boost pad."""
        nearest = None
        min_dist = float('inf')
        
        for pad in BOOST_PADS:
            dist = car_location.dist(pad)
            if dist < min_dist:
                min_dist = dist
                nearest = pad
        
        return nearest if nearest else car_location

    def calculate_platinum_target(self, my_car, ball_location, ball_velocity, ball_prediction, packet, car_location):
        """
        Diamond-level target calculation with advanced positioning and tactics.
        """
        ball_is_on_enemy_side = ball_location.y * (1 if self.team == 0 else -1) > 500
        distance_to_ball = car_location.dist(ball_location)
        
        # Check for aerial opportunities
        if self.should_attempt_advanced_aerial(my_car, ball_location, ball_velocity, car_location):
            return self.calculate_aerial_target(ball_location, ball_velocity)
        
        # Check for wall shots
        wall_shot_target = self.calculate_wall_shot(my_car, ball_location, car_location)
        if wall_shot_target is not None:
            return wall_shot_target
        
        # Check for ceiling shots
        ceiling_shot_target = self.calculate_ceiling_shot(my_car, ball_location, car_location)
        if ceiling_shot_target is not None:
            return ceiling_shot_target
        
        if ball_is_on_enemy_side and distance_to_ball < 3500:
            # Aggressive offensive play with advanced positioning
            if ball_prediction is not None and distance_to_ball > 1200:
                future_ball = find_slice_at_time(ball_prediction, packet.game_info.seconds_elapsed + 1.2)
                if future_ball is not None:
                    future_pos = Vec3(future_ball.physics.location)
                    # Advanced shot positioning with goal analysis
                    shot_target = self.calculate_optimal_shot_position(future_pos, ball_velocity)
                    return shot_target
                return ball_location
            else:
                return ball_location
        else:
            # Advanced defensive positioning
            if distance_to_ball < 2500:
                return ball_location
            else:
                # Dynamic defense positioning based on ball trajectory
                defense_pos = self.calculate_dynamic_defense(ball_location, ball_velocity, packet)
                
                # Check if teammate is already defending
                teammate_defending = False
                for _, teammate_pos, _ in self.teammate_positions:
                    if teammate_pos.dist(defense_pos) < 1000:
                        teammate_defending = True
                        break
                
                # If teammate defending, go for advanced midfield positioning
                if teammate_defending:
                    return self.calculate_midfield_position(ball_location, packet)
                
                return defense_pos

    def should_attempt_advanced_aerial(self, my_car, ball_location, ball_velocity, car_location):
        """Advanced aerial detection with trajectory analysis."""
        if ball_location.z < 300:
            return False
        
        # Check if ball is moving in a hittable trajectory
        ball_speed = ball_velocity.length()
        if ball_speed < 800:
            return False
        
        # Check if we can reach the ball
        time_to_ball = self.estimate_time_to_ball(car_location, ball_location, ball_velocity)
        if time_to_ball > 3.0:
            return False
        
        # Check if we have the speed to catch up
        car_speed = Vec3(my_car.physics.velocity).length()
        if car_speed < 1000 and ball_location.z > 500:
            return False
        
        return True

    def calculate_aerial_target(self, ball_location, ball_velocity):
        """Calculate optimal aerial interception point."""
        # Predict where the ball will be for aerial
        gravity = 650  # Rocket League gravity
        time_in_air = ball_velocity.z / gravity if ball_velocity.z > 0 else 0.5
        
        # Calculate landing position
        aerial_target = Vec3(
            ball_location.x + ball_velocity.x * time_in_air,
            ball_location.y + ball_velocity.y * time_in_air,
            0  # Aim for ground level
        )
        
        # Add offset for better aerial control
        direction_to_goal = (self.enemy_goal_pos - aerial_target).normalize()
        return aerial_target + direction_to_goal * 200

    def calculate_wall_shot(self, my_car, ball_location, car_location):
        """Calculate wall shot opportunities."""
        # Check if ball is near wall
        field_width = 4096
        if abs(ball_location.x) < field_width - 500:
            return None
        
        # Check if we're in position for wall shot
        wall_distance = abs(car_location.x) - (field_width - 200)
        if wall_distance > 300:
            return None
        
        # Calculate wall shot target
        wall_normal = Vec3(1 if ball_location.x > 0 else -1, 0, 0)
        shot_direction = (self.enemy_goal_pos - ball_location).normalize()
        
        # If angle is good for wall shot, return ball position
        dot_product = wall_normal.x * shot_direction.x
        if dot_product > 0.7:  # Sharp angle
            return ball_location
        
        return None

    def calculate_ceiling_shot(self, my_car, ball_location, car_location):
        """Calculate ceiling shot opportunities."""
        if ball_location.z < 1000 or abs(ball_location.x) > 3000:
            return None
        
        # Check if we can reach ceiling
        car_speed = Vec3(my_car.physics.velocity).length()
        if car_speed < 1500:
            return None
        
        # Calculate ceiling shot target
        ceiling_height = 2044
        time_to_ceiling = (ceiling_height - car_location.z) / car_speed
        
        if time_to_ceiling > 2.0:
            return None
        
        # Target ball position projected to ceiling
        return Vec3(ball_location.x, ball_location.y, ceiling_height - 100)

    def calculate_optimal_shot_position(self, ball_pos, ball_velocity):
        """Calculate best position to hit ball for goal."""
        # Consider ball velocity for shot timing
        ball_speed = ball_velocity.length()
        
        # Add offset based on ball speed (faster ball = more offset)
        speed_factor = min(ball_speed / 2000, 1.0)
        direction = (self.enemy_goal_pos - ball_pos).normalize()
        
        return ball_pos + direction * (300 + speed_factor * 300)

    def calculate_dynamic_defense(self, ball_location, ball_velocity, packet):
        """Dynamic defense positioning based on ball trajectory."""
        # Base defense position
        base_defense = self.friendly_goal_pos + (ball_location - self.friendly_goal_pos) * 0.4
        
        # Adjust based on ball velocity
        if ball_velocity.length() > 1000:
            # Ball moving fast, position further back
            velocity_direction = ball_velocity.normalize()
            if velocity_direction.y * (1 if self.team == 0 else -1) < 0:
                # Ball moving toward our goal
                base_defense = base_defense - velocity_direction * 500
        
        return base_defense

    def calculate_midfield_position(self, ball_location, packet):
        """Calculate optimal midfield positioning."""
        # Position between center and ball
        center = Vec3(0, 0, 0)
        midfield_pos = center + (ball_location - center) * 0.6
        
        # Add some randomness to avoid clustering
        midfield_pos.x += (self.index * 200 - 300)
        
        return midfield_pos

    def estimate_time_to_ball(self, car_pos, ball_pos, ball_velocity):
        """Estimate time to reach ball position."""
        distance = car_pos.dist(ball_pos)
        ball_speed = ball_velocity.length()
        
        # Simple estimation
        return distance / max(ball_speed, 500)

    def should_attempt_aerial(self, my_car, ball_location, car_velocity):
        """Determine if aerial attack is viable."""
        car_location = Vec3(my_car.physics.location)
        
        # Ball must be high
        if ball_location.z < 200:
            return False
        
        # Must have enough speed
        if car_velocity.length() < 600:
            return False
        
        # Must be relatively close
        if car_location.dist(ball_location) > 2000:
            return False
        
        # Good positioning angle
        to_ball = (ball_location - car_location).normalize()
        forward = Vec3(car_velocity).normalize() if car_velocity.length() > 0 else Vec3(1, 0, 0)
        
        return np.dot([to_ball.x, to_ball.y, to_ball.z], [forward.x, forward.y, forward.z]) > 0.5

    def wall_play_controls(self, my_car, ball_location, controls):
        """Enhance controls for wall play."""
        car_location = Vec3(my_car.physics.location)
        
        # More aggressive pitch for wall shots
        if abs(car_location.x) > 4200:
            controls.pitch = 0.3 if ball_location.z > car_location.z else -0.3
        
        return controls

    def evasion_controls(self, my_car, car_location, controls):
        """Controls for evading danger."""
        # Move toward center and slightly back
        if car_location.y * (1 if self.team == 0 else -1) < 0:
            controls.steer = -0.5 if car_location.x > 0 else 0.5
        
        return controls

    def should_flip_reset(self, my_car):
        """Check if flip reset is needed for recovery."""
        car_location = Vec3(my_car.physics.location)
        car_velocity = Vec3(my_car.physics.velocity)
        
        # Check if upside down or on roof
        rotation = my_car.physics.rotation
        if abs(rotation.pitch) > 1.0 or abs(rotation.roll) > 1.0:
            return True
        
        # Check if on ceiling and moving slowly
        if car_location.z > 1900 and car_velocity.length() < 500:
            return True
        
        return False

    def begin_flip_reset(self, packet):
        """Execute flip reset to recover from bad orientation."""
        self.active_sequence = Sequence([
            ControlStep(duration=0.1, controls=SimpleControllerState(jump=True, pitch=1)),
            ControlStep(duration=0.1, controls=SimpleControllerState(jump=False, pitch=1)),
            ControlStep(duration=0.8, controls=SimpleControllerState(throttle=0.5, pitch=-0.5)),
        ])
        
        return self.active_sequence.tick(packet)

    def should_ground_dribble(self, my_car, ball_location, car_location):
        """Check if ground dribbling is viable."""
        distance_to_ball = car_location.dist(ball_location)
        
        # Ball must be on ground
        if ball_location.z > 120:
            return False
        
        # Must be close to ball
        if distance_to_ball > 800:
            return False
        
        # Car must be moving reasonably fast
        car_speed = Vec3(my_car.physics.velocity).length()
        if car_speed < 800:
            return False
        
        return True

    def ground_dribble_controls(self, my_car, ball_location, controls):
        """Apply ground dribbling controls."""
        car_location = Vec3(my_car.physics.location)
        
        # Gentle touch to keep ball on ground
        to_ball = (ball_location - car_location).normalize()
        controls.throttle = 0.8
        controls.boost = False
        
        # Slight pitch up to keep ball in air slightly
        controls.pitch = 0.1
        
        return controls

    def ceiling_controls(self, my_car, ball_location, controls):
        """Controls for ceiling play."""
        car_location = Vec3(my_car.physics.location)
        
        # On ceiling, use pitch to control direction
        if car_location.z > 1800:
            # Point toward ball
            to_ball = (ball_location - car_location).normalize()
            controls.pitch = -to_ball.z * 0.5
            controls.yaw = to_ball.x * 0.3
        
        return controls

    def handle_kickoff(self, packet, ticks_elapsed):
        """Execute perfect kickoff sequence."""
        if self.kickoff_index >= 0:
            self.kickoff_index += round(ticks_elapsed)
        elif self.kickoff_index == -1:
            is_kickoff_taker = False
            ball_pos = np.array([packet.game_ball.physics.location.x, packet.game_ball.physics.location.y])
            positions = np.array([[car.physics.location.x, car.physics.location.y]
                                  for car in packet.game_cars[:packet.num_cars]])
            distances = np.linalg.norm(positions - ball_pos, axis=1)
            
            if abs(distances.min() - distances[self.index]) <= 10:
                is_kickoff_taker = True
                indices = np.argsort(distances)
                for index in indices:
                    if abs(distances[index] - distances[self.index]) <= 10 \
                            and packet.game_cars[index].team == self.team \
                            and index != self.index:
                        if self.team == 0:
                            is_left = positions[index, 0] < positions[self.index, 0]
                        else:
                            is_left = positions[index, 0] > positions[self.index, 0]
                        if not is_left:
                            is_kickoff_taker = False
                            break
            
            self.kickoff_index = 0 if is_kickoff_taker else -2
        
        if 0 <= self.kickoff_index < len(KICKOFF_NUMPY) and packet.game_ball.physics.location.y == 0:
            action = KICKOFF_NUMPY[self.kickoff_index]
            controls = SimpleControllerState()
            controls.throttle = action[0]
            controls.steer = action[1]
            controls.pitch = action[2]
            controls.yaw = action[3]
            controls.roll = action[4]
            controls.jump = action[5] > 0
            controls.boost = action[6] > 0
            controls.handbrake = action[7] > 0
            return controls
        
        return None

    def begin_advanced_aerial_attack(self, packet):
        """Advanced aerial attack with better timing and control."""
        self.send_quick_chat(team_only=False, quick_chat=QuickChatSelection.Information_IGotIt)
        
        self.active_sequence = Sequence([
            ControlStep(duration=0.08, controls=SimpleControllerState(jump=True)),
            ControlStep(duration=0.08, controls=SimpleControllerState(jump=False)),
            ControlStep(duration=0.3, controls=SimpleControllerState(jump=True, pitch=-0.7, yaw=0.15)),
            ControlStep(duration=1.5, controls=SimpleControllerState(pitch=-0.4, yaw=0.1, roll=0.05)),
        ])
        
        return self.active_sequence.tick(packet)

    def begin_front_flip(self, packet):
        """Execute front flip for recovery or speed."""
        self.active_sequence = Sequence([
            ControlStep(duration=0.05, controls=SimpleControllerState(jump=True)),
            ControlStep(duration=0.05, controls=SimpleControllerState(jump=False)),
            ControlStep(duration=0.2, controls=SimpleControllerState(jump=True, pitch=-1)),
            ControlStep(duration=0.8, controls=SimpleControllerState()),
        ])
        
        return self.active_sequence.tick(packet)

    def detect_incoming_demo(self, packet, my_car):
        """Detect if an enemy is about to demo us."""
        car_location = Vec3(my_car.physics.location)
        
        for _, enemy_pos, _ in self.enemy_positions:
            distance = car_location.dist(enemy_pos)
            if distance < 800:  # Enemy very close
                # Check if enemy is boosting toward us
                enemy_car = None
                for car in packet.game_cars[:packet.num_cars]:
                    if Vec3(car.physics.location).dist(enemy_pos) < 50:
                        enemy_car = car
                        break
                
                if enemy_car and enemy_car.is_super_sonic:
                    return True
        
        return False

    def anti_demo_controls(self, my_car, controls):
        """Controls to avoid or minimize demo damage."""
        # Boost away and jump
        controls.boost = True
        controls.jump = True
        controls.throttle = 1.0
        
        return controls
