import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from .utilities import convert_size, convert_size_round
from scipy.interpolate import UnivariateSpline

INDUSTRIAL_GOOD_ = "Units of Industrial Good"


def factory_1(order):
    return np.array([order*2, order*3])/1000

def factory_2(order):
    return np.array([np.sqrt(order)*10, order*5])/1000

def factory_3(order):
    return np.array([order*order/1000, order ])/1000


def generate_data():
    x = []
    y = []
    for order in range(1,2000):

            if (order > 500 and order <= 1000):
                y.append(factory_1(500) + factory_2(order-500))
                x.append(order)
            elif(order > 1000):
                #print(order)
                y.append(factory_1(500) + factory_2(500) + factory_3(order - 1000))
                x.append(order)
            else :
                y.append(factory_1(order))
                x.append(order)

    x = np.array(x)
    y = np.array(y)

    df = pd.DataFrame({"Raw Good a":y.T[0]/x, "Raw Good":y.T[0], "Industrial Good a":y.T[1]/x, "Industrial Good":y.T[1]}, index = pd.Series(x, name=(
                "%s" % INDUSTRIAL_GOOD_)))
    return df

def plot():
    df = generate_data()

    plt.figure(figsize=(6, 3))
    sns.lineplot(data=df[["Raw Good a", "Industrial Good a"]], palette="gray")
    xticks = plt.xticks()[0]


    xticks_tr = [convert_size(k, "") if k >= 0 else "" for k in xticks]
    xticks_tr[-1] = ""


    plt.xticks(xticks, labels=xticks_tr)
    plt.savefig("./output/plots/coeffs.png", bbox_inches='tight', pad_inches=0)
    plt.cla()

    plt.figure(figsize=(6, 3))

    sns.lineplot(data=df[["Raw Good", "Industrial Good"]], palette="gray")

    xticks_tr = [convert_size(k, "") if k >= 0 else "" for k in xticks]
    xticks_tr[-1] = ""

    yticks = plt.yticks()[0]
    yticks_tr = [convert_size_round(k, "") if k >= 0 else "" for k in yticks]
    yticks_tr[-1] = ""

    plt.yticks(yticks, labels=yticks_tr)

    plt.savefig("./output/plots/units.png", bbox_inches='tight', pad_inches=0)
    plt.cla()


def get_io_approximations():
    df = generate_data()[["Raw Good a", "Industrial Good a"]]
    x = df.index

    y = df["Raw Good a"].values
    a = UnivariateSpline(x, y, k = 1, s=0)

    y = df["Industrial Good a"].values
    b = UnivariateSpline(x, y, k=1, s=0)

    return a, b


if __name__ == "__main__":
    plot()













