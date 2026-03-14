import numpy as np
import struct
from array import array
from os.path import join
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class LoadData:
    def __init__(self,image_train_file, label_train_file, image_test_file, label_test_file):
        self.image_train_file = image_train_file
        self.label_train_file = label_train_file
        self.image_test_file = image_test_file
        self.label_test_file = label_test_file
    def ReadData(self, image_file, label_file):
        with open(label_file, 'rb') as file:
            magic, size = struct.unpack('>II', file.read(8))
            if magic != 2049:
                raise ValueError("label not true, magic is {}".format(magic))
            label = array('B', file.read())
        
        
        with open(image_file, 'rb') as file:
            magic,size,rows,cols = struct.unpack('>IIII', file.read(16))
            if magic != 2051:
                raise ValueError("image not true, magic is {}").format(magic)
            img_file = array('B', file.read())
            
        image = []
        for i in range(size):
            image.append([0] * rows * cols)
        for i in range(size):
            img = np.array(img_file[i*rows*cols :(i+1)*rows*cols])
            img = img.reshape(rows*cols)
            image[i][:] = img
        
        return np.array(image), np.array(label)
    def Load(self):
        x_train, y_train = self.ReadData(self.image_train_file, self.label_train_file)
        x_test, y_test = self.ReadData(self.image_test_file, self.label_test_file)
        return (x_train, y_train), (x_test, y_test)
    
INPUT = 'data'
IMAGE_TRAIN_FILE = join(INPUT,'train-images.idx3-ubyte')
LABEL_TRAIN_FILE = join(INPUT,'train-labels.idx1-ubyte')
IMAGE_TEST_FILE = join(INPUT,'test-images.idx3-ubyte')
LABEL_TEST_FILE = join(INPUT,'test-labels.idx1-ubyte')
mnist = LoadData(
    image_train_file = IMAGE_TRAIN_FILE,
    label_train_file = LABEL_TRAIN_FILE,
    image_test_file = IMAGE_TEST_FILE,
    label_test_file = LABEL_TEST_FILE
)

(x_train, y_train),(x_test, y_test) = mnist.Load()
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size = 0.05, stratify = y_train)
scaler = StandardScaler()
scaler.fit(x_train)
scaler.transform(x_train)
scaler.transform(x_val)
scaler.transform(x_test)


            
            
            
        
    