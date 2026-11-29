import random
import control_car

class SimpleAgent:
    def __init__(self):
        self.previous_action = None

    def act(self, obs):
        left, front, right = obs

        if left is None:
            left = -1.0
        if right is None:
            right = -1.0
        if front is None:
            front = -1.0

        if front < 20:
            action = [-1.0, 0.0]
        elif front < 50:
            action = [0.0, 1.0 if right > left else -1.0]
        elif left < 20:
            action = [0.0, 1.0]
        elif right < 20:
            action = [0.0, -1.0]
       # elif random.randint(1, 100) < 10:
        #    action = [0.0, random.choice([-1.0, 1.0])]
        else:
            action = [1.0, 0.0]

        # Only return the action if it is repeated
        if action == self.previous_action:
            self.previous_action = action
            return action

        self.previous_action = action
        return [0.0, 0.0]


if __name__ == "__main__":
    print(
        f"d3: {control_car.distance3} | "
        f"d2: {control_car.distance2} | "
        f"d1: {control_car.distance1}"
    )
    
    agent=SimpleAgent()
    while control_car.driving:
        print(
                f"d3: {control_car.distance3} | "
                f"d2: {control_car.distance2} | "
                f"d1: {control_car.distance1}"
            )
        action=agent.act([control_car.distance3,control_car.distance2,control_car.distance1])
        
        print(action)

        if action == [-1.0, 0.0]:
            control_car.backwards()
        elif action == [0.0, 1.0]:
            control_car.left()
        elif action == [0.0, -1.0]:
            control_car.right()
        elif action == [1.0, 0.0]:
            control_car.forwards()



        