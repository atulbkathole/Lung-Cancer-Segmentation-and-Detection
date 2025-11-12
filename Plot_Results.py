import warnings
import seaborn as sn
import pandas as pd
from sklearn.metrics import roc_curve
from itertools import cycle
import matplotlib
from prettytable import PrettyTable

from Image_Results import Image_Results_1, Image_Results_2

warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics

no_of_dataset = 2


def stats(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v


def plot_results_conv():
    # matplotlib.use('TkAgg')
    Result = np.load('Fitness.npy', allow_pickle=True)
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'CSO-AHSS-PSM', 'AOA-AHSS-PSM', 'AGTO-AHSS-PSM', '00A-AHSS-PSM', 'ARV-OOA-AHSS-PSM']

    for i in range(Result.shape[0]):
        Terms = ['Worst', 'Best', 'Mean', 'Median', 'Std']
        Conv_Graph = np.zeros((5, 5))
        for j in range(5):  # for 5 algms
            Conv_Graph[j, :] = stats(Fitness[i, j, :])
            # a = 1
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('-------------------------------------------------- Dataset', i + 1, 'Statistical Report ',
              '--------------------------------------------------')

        print(Table)

        length = np.arange(50)
        Conv_Graph = Fitness[i]
        # Conv_Graph = np.reshape(BestFit[i], (8, 20))
        # Algorithm = ['TERMS','SSA', 'DOA', 'BOA', 'FOA', 'PROPOSED']
        plt.plot(length, Conv_Graph[0, :], color='r', linewidth=3, marker='*', markerfacecolor='red', markersize=12,
                 label='CSO-AHSS-PSM ')
        plt.plot(length, Conv_Graph[1, :], color='c', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=12,
                 label='AOA-AHSS-PSM ')
        plt.plot(length, Conv_Graph[2, :], color='b', linewidth=3, marker='*', markerfacecolor='cyan',
                 markersize=12,
                 label='AGTO-AHSS-PSM ')
        plt.plot(length, Conv_Graph[3, :], color='y', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=12,
                 label='OOA-AHSS-PSM ')
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
                 markersize=12,
                 label='ARV-OOA-AHSS-PSM')
        plt.xlabel('Iteration', fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.ylabel('Cost Function', fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.xticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.legend(loc=1, prop={'weight':'bold', 'size':12})
        plt.savefig("./Results/Dataset_%s_%s_Conv.png" % (i + 1, 1))
        plt.show()


#
# def plot_results_tab():
#     eval1 = np.load('Eval_all_LR.npy', allow_pickle=True)
#     Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1-Score', 'MCC']
#     Graph_Terms = [0, 1, 2, 3]
#     # Graph_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8]
#     Algorithm = ['TERMS', 'AOA-HADN-AM', 'BWO-HADN-AM', 'STBO-HADN-AM', 'SMO-HADN-AM', 'HSTSMO-HADN-AM']
#     Classifier = ['TERMS', 'CNN', 'RESNET', 'LSTM', 'LSTM+RESNET', 'HSTSMO-HADN-AM']
#     for i in range(eval1.shape[0]):
#         value1 = eval1[i, 4, :, 4:]
#
#         Table = PrettyTable()
#         Table.add_column(Algorithm[0], Terms)
#         for j in range(len(Algorithm) - 1):
#             Table.add_column(Algorithm[j + 1], value1[j, :])
#         print('-------------------------------------------------- Dataset', i + 1, 'Algorithm Comparison',
#               '--------------------------------------------------')
#         print(Table)
#
#         Table = PrettyTable()
#         Table.add_column(Classifier[0], Terms)
#         for j in range(len(Classifier) - 1):
#             Table.add_column(Classifier[j + 1], value1[len(Algorithm) + j - 1, :])
#         print('-------------------------------------------------- Dataset', i + 1, 'Classifier Comparison',
#               '--------------------------------------------------')
#         print(Table)
#
#


def plot_results_seg():
    Eval_all = np.load('Eval_all_seg.npy', allow_pickle=True)
    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Algorithm = ['TERMS', 'UNet', 'Resnet', 'YoloV3', 'SSD', 'YoloV3-+SSD']
    Methods = ['UNet', 'YoloV3', 'SSD', 'YoloV3-+SSD', 'PROPOSED']
    Terms = ['Dice Coefficient', 'Jaccard', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV',
             'FDR', 'F1-Score', 'MCC']
    Full = ['TERMS', 'BOA', 'COA', 'GSO', 'BWO', 'PROPOSED', 'UNet [30]', 'DeepLabV3 [31]', 'MC-DeepLabV3 [32]',
            'G-RDA-DeepLabV3 [33]', 'IBWO-AMC-Deeplabv3+']
    # for i in range(Eval_all.shape[0]):
    #     value1 = Eval_all[i, 4, :, 4:]
    #     Table = PrettyTable()
    #     Table.add_column(Algorithm[0], Terms)
    #     Table.add_column(Algorithm[1], value1[0, :])
    #     Table.add_column(Algorithm[2], value1[1, :])
    #     Table.add_column(Algorithm[3], value1[2, :])
    #     Table.add_column(Algorithm[4], value1[3, :])
    #     Table.add_column(Algorithm[5], value1[4, :])
    #     print('-------------------------------------------------- Algorithm Comparison', i + 1,
    #     '--------------------------------------------------')
    #     print(Table)

    for n in range(Eval_all.shape[0]):
        value_all = Eval_all[n, :]

        stats = np.zeros((value_all[0].shape[1] - 4, value_all.shape[0] + 4, 5))
        for i in range(4, value_all[0].shape[1] - 9):
            for j in range(value_all.shape[0] + 4):
                if j < value_all.shape[0]:
                    stats[i, j, 0] = np.max(value_all[j][:, i])
                    stats[i, j, 1] = np.min(value_all[j][:, i])
                    stats[i, j, 2] = np.mean(value_all[j][:, i])
                    stats[i, j, 3] = np.median(value_all[j][:, i])
                    stats[i, j, 4] = np.std(value_all[j][:, i])

            # print(Terms[i - 4])
            # Table = PrettyTable()
            #
            # Table.add_column(Algorithm[0], Statistics)
            # for j in range(5):
            #     Table.add_column(Algorithm[j + 1], stats[i, j, :])
            # print('-------------------------------------------------- Dataset ', n+1,  'Classifier Comparison', Terms[i - 4],
            #       '--------------------------------------------------')
            # print(Table)

            X = np.arange(stats.shape[2])
            fig = plt.figure()
            ax = fig.add_axes([0.12, 0.12, 0.7, 0.7])


            ax.bar(X + 0.00, stats[i, 0, :], color='c', width=0.15, label="CSO-AHSS-PSM")
            ax.bar(X + 0.15, stats[i, 1, :], color='g', width=0.15, label="AOA-AHSS-PSM")
            ax.bar(X + 0.30, stats[i, 2, :], color='r', width=0.15, label="AGTO-AHSS-PSM")
            ax.bar(X + 0.45, stats[i, 3, :], color='m', width=0.15, label="OOA-AHSS-PSM")
            ax.bar(X + 0.60, stats[i, 4, :], color='k', width=0.15, label="ARV-AHSS-PSM")
            plt.yticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.xticks(X + 0.20, ('BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD'), fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.xlabel('Statisticsal Analysis', fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.ylabel(Terms[i - 4], fontname='Arial', fontsize=14, fontweight='bold', color='k')
            dot_markers = [plt.Line2D([2], [2], marker='o', color='w', markerfacecolor=color, markersize=12) for color
                           in ['c', 'g', 'r', 'm', 'k']]
            plt.legend(dot_markers, ['CSO-AHSS-PSM', 'AOA-AHSS-PSM', 'AGTO-AHSS-PSM', 'OOA-AHSS-PSM', 'ARV-AHSS-PSM'],
                       loc='upper center', bbox_to_anchor=(0.5, 1.27), fontsize=14, frameon=False, ncol=2,
                       prop={'weight': 'bold', 'size': 12})

            path1 = "./Results/Dataset_%s_seg_%s_alg.png" % (str(n + 1), Terms[i - 4])
            plt.savefig(path1)
            plt.show()

            fig = plt.figure()
            ax = fig.add_axes([0.12, 0.12, 0.7, 0.7])
            ax.bar(X + 0.00, stats[i, 5, :], color='#ff1654', width=0.15, label="Binary Thresholding")
            ax.bar(X + 0.15, stats[i, 6, :], color='#8ac926', width=0.15, label="RG")
            ax.bar(X + 0.30, stats[i, 7, :], color='#9e2a2b', width=0.15, label="WA")
            ax.bar(X + 0.45, stats[i, 8, :], color='#197278', width=0.15, label="RG + WA")
            ax.bar(X + 0.60, stats[i, 4, :], color='k', width=0.15, label="ARV-OOA-AHSS-PSM")
            plt.yticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.xticks(X + 0.20, ('BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD'), fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.xlabel('Statisticsal Analysis', fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.ylabel(Terms[i - 4], fontname='Arial', fontsize=14, fontweight='bold', color='k')
            dot_markers = [plt.Line2D([2], [2], marker='o', color='w', markerfacecolor=color, markersize=12) for color in ['#ff1654','#8ac926', '#9e2a2b', '#197278', 'k' ]]
            plt.legend(dot_markers, ['Binary Thresholding', 'RG', 'WA', 'RG + WA', 'ARV-OOA-AHSS-PSM'], loc='upper center', bbox_to_anchor=(0.5, 1.25), fontsize=14, frameon=False, ncol=2,  prop={'weight':'bold', 'size':12})

            path1 = "./Results/Dataset_%s_seg_%s_met.png" % (str(n + 1), Terms[i - 4])
            plt.savefig(path1)
            plt.show()


def plot_results_1():
    # matplotlib.use('TkAgg')
    eval = np.load('Evaluate_all.npy', allow_pickle=True)  # [:, :, :, :, :, 0]
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1-Score', 'MCC']
    Graph_Term = [0, 3, 4, 5, 8]
    Algorithm = ['TERMS', 'CSO', 'AOA', 'AGTO', '00A', 'PROPOSED']
    Classifier = ['TERMS', 'ResNet', 'Inception', 'MobileNet', 'Shufflenet', 'ReShNet-AM']
    for i in range(eval.shape[0]):
        value = eval[i, 0, 4, :, 4:]
        # Table = PrettyTable()
        # Table.add_column(Algorithm[0], Terms)
        # for j in range(len(Algorithm) - 1):
        #     Table.add_column(Algorithm[j + 1], value[j, :])
        # print('-------------------------------------------------- Dataset - ', i + 1, ' - 75%-Algorithm Comparison ',
        #       '--------------------------------------------------')
        # print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Terms)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- Dataset - ', i + 1, ' - 75%-Classifier Comparison',
              '--------------------------------------------------')
        print(Table)

    for i in range(eval.shape[0]):
        for j in range(len(Graph_Term)):
            Graph = np.zeros((eval.shape[1], eval.shape[3]))
            for k in range(eval.shape[1]):
                for l in range(eval.shape[3]):
                    if j == 9:
                        Graph[k, l] = eval[i, k, 4, l, Graph_Term[j] + 4]
                    else:
                        Graph[k, l] = eval[i, k, 4, l, Graph_Term[j] + 4]
            # learnper = ['4', '16', '32', '64', '128']
            # plt.plot(learnper, Graph[:, 0], color='r', linewidth=3, marker='o', markerfacecolor='blue', markersize=12,
            #          label="CSO")
            # plt.plot(learnper, Graph[:, 1], color='g', linewidth=3, marker='o', markerfacecolor='red', markersize=12,
            #          label="AOA")
            # plt.plot(learnper, Graph[:, 2], color='b', linewidth=3, marker='o', markerfacecolor='green', markersize=12,
            #          label="AGTO")
            # plt.plot(learnper, Graph[:, 3], color='m', linewidth=3, marker='o', markerfacecolor='yellow', markersize=12,
            #          label="OOA")
            # plt.plot(learnper, Graph[:, 4], color='k', linewidth=3, marker='o', markerfacecolor='cyan', markersize=12,
            #          label="PROPOSED")
            # plt.xticks(learnper, ('Linear', 'ReLU', 'TanH', 'Softmax', 'Sigmoid'))
            # plt.xlabel('Activation Function')
            # plt.ylabel(Terms[Graph_Term[j]])
            # # plt.ylim([80, 100])
            # plt.legend(loc=4)
            # path1 = "./Results/Dataset_%s_%s_line.png" % (i + 1, Terms[Graph_Term[j]])
            # plt.savefig(path1)
            # plt.show()

            fig = plt.figure()
            # ax = plt.axes(projection="3d")
            ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
            X = np.arange(5)
            ax.bar(X + 0.00, Graph[:, 5], color='#8f2d56', width=0.15, label="ResNet")
            ax.bar(X + 0.15, Graph[:, 6], color='#b388eb', width=0.15, label="Inception")
            ax.bar(X + 0.30, Graph[:, 7], color='#219ebc', width=0.15, label="MobileNet")
            ax.bar(X + 0.45, Graph[:, 8], color='#f77f00', width=0.15, label="Shufflenet")
            ax.bar(X + 0.60, Graph[:, 9], color='k', width=0.15, label="ReShNet-AM")
            plt.xticks(X + 0.25, ('Linear', 'ReLU', 'TanH', 'Softmax', 'Sigmoid'), fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.xlabel('Activation Function', fontname='Arial', fontsize=14, fontweight='bold', color='k')
            plt.ylabel(Terms[Graph_Term[j]], fontname='Arial', fontsize=14, fontweight='bold', color='k')
            # plt.legend(loc=1, prop={'weight':'bold', 'size':12})
            dot_markers = [plt.Line2D([2], [2], marker='o', color='w', markerfacecolor=color, markersize=12) for color in ['#8f2d56','#b388eb', '#219ebc', '#f77f00', 'k' ]]
            plt.legend(dot_markers, ['ResNet', 'Inception', 'MobileNet', 'Shufflenet', 'ReShNet-AM'], loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=14, frameon=False, ncol=3,  prop={'weight':'bold', 'size':12})
            plt.yticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
            path1 = "./Results/Dataset_%s_%s_bar.png" % (i + 1, Terms[Graph_Term[j]])
            plt.savefig(path1)
            plt.show()


def plot_roc():
    lw = 2
    cls = ['ResNet', 'Inception', 'MobileNet', 'Shufflenet', 'ReShNet-AM']
    colors = cycle(["c", "m", "k", "green", "r"])
    Predicted = np.load('roc_score.npy', allow_pickle=True)
    Actual = np.load('roc_act.npy', allow_pickle=True)
    for i in range(len(Actual)):  # For all Datasets
        for j, color in zip(range(5), colors):  # For all classifiers
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual[i, 3, j], Predicted[i, 3, j])
            auc = metrics.roc_auc_score(Actual[i, 3, j], Predicted[i, 3, j])
            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label=cls[j]
            )
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.ylabel("True Positive Rate", fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.xticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname='Arial', fontsize=14, fontweight='bold', color='k')
        plt.title("ROC Curve")
        plt.legend(loc="lower right", prop={'weight':'bold', 'size':12})
        path = "./Results/Dataset_%s_ROC.png" % (i + 1)
        plt.savefig(path)
        plt.show()


if __name__ == '__main__':
    # plot_results_conv()  # used
    # plot_results_1()
    # plot_roc()
    plot_results_seg()
    # Image_Results_1()  # used
    # Image_Results_2()  # used
