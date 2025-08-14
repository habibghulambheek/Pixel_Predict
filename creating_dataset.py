import os
import numpy as np
import pandas as pd
from matplotlib.image import imread
curr_dir = os.getcwd()
zero_folder_path = os.path.join(curr_dir, "trainingSet", "trainingSet", "trainingSet", "0")
one_folder_path  = os.path.join(curr_dir, "trainingSet", "trainingSet", "trainingSet", "1")
zero_imgs = sorted(os.listdir(zero_folder_path),  key=lambda x: int(x[4:-4]))
one_imgs = sorted(os.listdir(one_folder_path),  key=lambda x: int(x[4:-4]))

no_of_pixels = 28*28
pixels = []
labels = []
m = len(zero_imgs) 
n = len(one_imgs) 
# merge_sort as the imgs are sorted in ascending order
i = 0
j = 0

while j < n and i < m:
    if  int(zero_imgs[i][4:-4]) <= int(one_imgs[j][4:-4]) :
        pixels.append(imread(os.path.join(zero_folder_path,zero_imgs[i])).flatten())
        labels.append(0)
        print(zero_imgs[i])
        i += 1

    else:
        pixels.append(imread(os.path.join(one_folder_path , one_imgs[j])).flatten())
        labels.append(1)
        print(one_imgs[j])

        j  += 1

while (i < m):
    pixels.append(imread(os.path.join(zero_folder_path,zero_imgs[i])).flatten())
    print(zero_imgs[i])
    labels.append(0)
    i += 1

while (j < n):
    pixels.append(imread(os.path.join(one_folder_path , one_imgs[j])).flatten())
    print(one_imgs[j])
    labels.append(1)
    j  += 1

labels = np.array(labels).reshape(-1,1)
pixels = np.array(pixels)
dataset = np.hstack((labels, pixels))
header = ['Label']

for k in range(no_of_pixels):
    header.append(f'Pixel_{k+1}') 

df_dataset = pd.DataFrame(dataset, columns= header)
print(df_dataset.tail(10))
df_dataset.to_csv('mnist_binary.csv', index = False)