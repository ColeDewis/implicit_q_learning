import numpy as np
import matplotlib.pyplot as plt
import json
import re


with open("tmp/IQL_0.txt", "r") as f:
    lines = f.readlines()

# print(lines[0])
ret, qs = lines[-1].split("[")

print(f"step: {ret.split(' ')[0]}")
print(f"return: {ret.split(' ')[1]}")
mean_q_values = json.loads(re.sub(' +', ' ', f"[{qs[:-2].strip()}]").replace(' ', ','))

steps = np.linspace(0, len(mean_q_values), len(mean_q_values))
plt.plot(steps, mean_q_values)

# Add labels and a title (optional)
plt.xlabel("X-axis Label")
plt.ylabel("Y-axis Label")
plt.title("Simple Line Plot")

# Display the plot
plt.show()