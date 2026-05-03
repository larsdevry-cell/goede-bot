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
        
        # Check if demoed and recover
        if my_car.is_demolished:
            self.is_demoed = True
            self.demo_recovery_timer = 120  # 1 second recovery
        
        if self.is_demoed and self.demo_recovery_timer > 0:
            self.demo_recovery_timer -= ticks_elapsed
            if self.demo_recovery_timer <= 0:
                self.is_demoed = False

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
        
        # Aerial maneuvers
        if self.should_attempt_aerial(my_car, ball_location, car_velocity):
            return self.begin_aerial_attack(packet)
        
        # Wall play detection
        if abs(car_location.x) > 4000 and car_location.z > 100:
            controls = self.wall_play_controls(my_car, ball_location, controls)
        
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
        """Intelligent boost pad decision making."""
        if my_car.boost > 80:
            return False
        
        # Don't go for boost if ball is close
        if car_location.dist(ball_location) < 1500:
            return False
        
        # Go for boost if low and far from action
        if my_car.boost < 20 and car_location.dist(ball_location) > 2000:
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
        Platinum-level target calculation with team awareness and positioning.
        """
        ball_is_on_enemy_side = ball_location.y * (1 if self.team == 0 else -1) > 500
        distance_to_ball = car_location.dist(ball_location)
        
        if ball_is_on_enemy_side and distance_to_ball < 3500:
            # Aggressive offensive play
            if ball_prediction is not None and distance_to_ball > 1200:
                future_ball = find_slice_at_time(ball_prediction, packet.game_info.seconds_elapsed + 1.2)
                if future_ball is not None:
                    future_pos = Vec3(future_ball.physics.location)
                    # Add slight offset toward enemy goal for better shot
                    direction = (self.enemy_goal_pos - future_pos).normalize()
                    return future_pos + direction * 500
                return ball_location
            else:
                return ball_location
        else:
            # Defensive positioning
            if distance_to_ball < 2500:
                return ball_location
            else:
                # Position between ball and goal with some offset
                defense_pos = self.friendly_goal_pos + (ball_location - self.friendly_goal_pos) * 0.35
                
                # Check if teammate is already defending
                teammate_defending = False
                for _, teammate_pos, _ in self.teammate_positions:
                    if teammate_pos.dist(defense_pos) < 1000:
                        teammate_defending = True
                        break
                
                # If teammate defending, go for mid-field boost/positioning
                if teammate_defending:
                    return Vec3(0, -2000, 0) if self.team == 0 else Vec3(0, 2000, 0)
                
                return defense_pos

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

    def is_under_pressure(self, my_car, ball_location, car_location):
        """Check if bot is under immediate threat."""
        # Check if enemies are nearby
        nearby_enemies = [pos for _, pos, _ in self.enemy_positions if car_location.dist(pos) < 1500]
        return len(nearby_enemies) > 0 and car_location.dist(ball_location) > 2000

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

    def begin_aerial_attack(self, packet):
        """Advanced aerial attack sequence."""
        self.send_quick_chat(team_only=False, quick_chat=QuickChatSelection.Information_IGotIt)
        
        self.active_sequence = Sequence([
            ControlStep(duration=0.05, controls=SimpleControllerState(jump=True)),
            ControlStep(duration=0.05, controls=SimpleControllerState(jump=False)),
            ControlStep(duration=0.25, controls=SimpleControllerState(jump=True, pitch=-0.6, yaw=0.2)),
            ControlStep(duration=1.2, controls=SimpleControllerState(pitch=-0.3, yaw=0.1)),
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
