import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Input variables
temperature = ctrl.Antecedent(np.arange(0, 41, 1), 'temperature')
humidity = ctrl.Antecedent(np.arange(0, 101, 1), 'humidity')

# Output variable
fan_speed = ctrl.Consequent(np.arange(0, 101, 1), 'fan_speed')

# Membership functions for temperature
temperature['cold'] = fuzz.trimf(temperature.universe, [0, 0, 20])
temperature['warm'] = fuzz.trimf(temperature.universe, [15, 25, 30])
temperature['hot'] = fuzz.trimf(temperature.universe, [25, 40, 40])

# Membership functions for humidity
humidity['low'] = fuzz.trimf(humidity.universe, [0, 0, 40])
humidity['medium'] = fuzz.trimf(humidity.universe, [30, 50, 70])
humidity['high'] = fuzz.trimf(humidity.universe, [60, 100, 100])

# Membership functions for fan speed
fan_speed['low'] = fuzz.trimf(fan_speed.universe, [0, 0, 30])
fan_speed['medium'] = fuzz.trimf(fan_speed.universe, [20, 50, 60])
fan_speed['high'] = fuzz.trimf(fan_speed.universe, [50, 100, 100])

# Fuzzy Rules
rule1 = ctrl.Rule(temperature['cold'], fan_speed['low'])
rule2 = ctrl.Rule(temperature['warm'] & humidity['medium'], fan_speed['medium'])
rule3 = ctrl.Rule(temperature['hot'], fan_speed['high'])
rule4 = ctrl.Rule(temperature['hot'] & humidity['high'], fan_speed['high'])
rule5 = ctrl.Rule(temperature['warm'] & humidity['low'], fan_speed['low'])

# Control system
fan_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
fan_sim = ctrl.ControlSystemSimulation(fan_ctrl)

# Input values
fan_sim.input['temperature'] = 30
fan_sim.input['humidity'] = 65

# Compute output
fan_sim.compute()

print("Fan Speed:", fan_sim.output['fan_speed'])

# Visualization
fan_speed.view(sim=fan_sim)