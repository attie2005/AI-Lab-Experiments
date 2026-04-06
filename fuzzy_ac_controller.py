import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt



temperature = ctrl.Antecedent(np.arange(0, 41, 1), 'temperature')
humidity = ctrl.Antecedent(np.arange(0, 101, 1), 'humidity')
---

fan_speed = ctrl.Consequent(np.arange(0, 101, 1), 'fan_speed')




temperature['cold'] = fuzz.trimf(temperature.universe, [0, 0, 20])
temperature['warm'] = fuzz.trimf(temperature.universe, [15, 25, 30])
temperature['hot'] = fuzz.trimf(temperature.universe, [25, 40, 40])

humidity['low'] = fuzz.trimf(humidity.universe, [0, 0, 40])
humidity['medium'] = fuzz.trimf(humidity.universe, [30, 50, 70])
humidity['high'] = fuzz.trimf(humidity.universe, [60, 100, 100])

fan_speed['low'] = fuzz.trimf(fan_speed.universe, [0, 0, 30])
fan_speed['medium'] = fuzz.trimf(fan_speed.universe, [20, 50, 70])
fan_speed['high'] = fuzz.trimf(fan_speed.universe, [60, 100, 100])


print("Displaying membership function graphs...")

temperature.view()
humidity.view()
fan_speed.view()




rule1 = ctrl.Rule(temperature['cold'], fan_speed['low'])

rule2 = ctrl.Rule(temperature['warm'] & humidity['medium'],
                  fan_speed['medium'])

rule3 = ctrl.Rule(temperature['hot'], fan_speed['high'])

rule4 = ctrl.Rule(temperature['hot'] & humidity['high'],
                  fan_speed['high'])

rule5 = ctrl.Rule(temperature['warm'] & humidity['low'],
                  fan_speed['low'])

-

fan_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])

fan_sim = ctrl.ControlSystemSimulation(fan_ctrl)



temp = float(input("Enter Temperature (°C): "))
hum = float(input("Enter Humidity (%): "))

fan_sim.input['temperature'] = temp
fan_sim.input['humidity'] = hum



fan_sim.compute()



print("\nCalculated Fan Speed:")
print(fan_sim.output['fan_speed'], "%")



fan_speed.view(sim=fan_sim)

plt.show()