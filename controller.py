import numpy as np
import pygame

class Controller:
    def __init__(self):
        # self.gripper_closed = None

        # pygame.init()
        # pygame.joystick.init()

        # self.joystick = pygame.joystick.Joystick(0)
        # self.joystick.init()
        self.gripper_closed = None

        pygame.init()
        pygame.display.set_mode((100, 100))  # Needed for event loop

        # Center the mouse and hide cursor
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)

    def get_action(self):
        action = np.zeros(9)
        gripper_button_pressed = False

        keys = pygame.key.get_pressed()
        mouse_buttons = pygame.mouse.get_pressed()

        mouse_dx, mouse_dy = pygame.mouse.get_rel()

        # Map WASD to joint 1 and joint 2
        if keys[pygame.K_w]:
            action[1] = 1.0
        elif keys[pygame.K_s]:
            action[1] = -1.0

        if keys[pygame.K_a]:
            action[0] = 1.0
        elif keys[pygame.K_d]:
            action[0] = -1.0

        # Map mouse movement to joints 3 and 4
        action[3] = -mouse_dx / 10.0  # Scale as needed
        action[2] = mouse_dy / 10.0

        if mouse_buttons[0]:  # Left click
            self.gripper_closed = True
            gripper_button_pressed = True
            print("M1 pressed: gripper close")
        elif mouse_buttons[2]:  # Right click
            self.gripper_closed = False
            gripper_button_pressed = True
            print("M2 pressed: gripper open")

        # Map keys to buttons
        if keys[pygame.K_z]:
            action[4] = -1.0
            print("Q pressed")
        elif keys[pygame.K_x]:
            action[4] = 1.0
            print("E pressed")
        elif keys[pygame.K_q]:
            action[5] = 1.0
            print("Z pressed")
        elif keys[pygame.K_e]:
            action[5] = -1.0
            print("X pressed")
        elif keys[pygame.K_c]:
            action[6] = -1.0
            print("C pressed")
        elif keys[pygame.K_v]:
            action[6] = 1.0
            print("V pressed")
        elif keys[pygame.K_LEFT]:
            action[7] = 1.0
            print("LEFT pressed")
        elif keys[pygame.K_RIGHT]:
            action[7] = -1.0
            print("RIGHT pressed")

        mask = np.abs(action) >= 0.1
        action = action * mask
        action = np.where(action == -0.0, 0.0, action) # zero out the actions if its less than 0.1 

        if np.all(action == 0) and gripper_button_pressed == False:
            action = None
        else:
            if self.gripper_closed == True:
                action[7] = -1.0
                action[8] = -1.0
            elif self.gripper_closed == False:
                action[7] = 1.0
                action[8] = 1.0

        return action