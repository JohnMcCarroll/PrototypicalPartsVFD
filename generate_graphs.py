import pickle
import os
import matplotlib.pyplot as plt


with open('results.pkl', 'rb') as f:
    dir = './graphs'
    if not os.path.exists(dir):
        os.mkdir(dir)
    data = pickle.load(f)

    x = [100000,200000,300000,400000]
    reward_total = list(data['reward'])

    reward_time = [data['decomposed_rewards'][x]['time'] for x in range(4)]
    reward_movement = [data['decomposed_rewards'][x]['movement'] for x in range(4)]
    reward_new_tile = [data['decomposed_rewards'][x]['new_tile'] for x in range(4)]
    reward_out_of_bounds = [data['decomposed_rewards'][x]['out_of_bounds'] for x in range(4)]
    

    def plot(x, y, label):
        plt.plot(x, y, label = label)
        plt.xlabel("Number of environment interactions")
        plt.ylabel("Reward Value")
        plt.title("Number of Environment Interactions vs "+label)
        plt.legend()
        plt.savefig('./graphs/'+label+".png")
        plt.clf()

    plot(x, reward_total, "Total Reward")
    plot(x, reward_time, "Time Reward")
    plot(x, reward_movement, "Movement Reward")
    plot(x, reward_new_tile, "New Tile Reward")
    plot(x, reward_out_of_bounds, "Out of Bounds Reward")