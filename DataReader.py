import os
import glob
import random
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
class DataReader:

    def readimage(self,img_path):
        print("+==========="+str(img_path))
        img = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(img,channels=3)
        img = tf.image.resize(img,(128, 128))
        img = img / 255.0
        return img

    def readimage1(self,img_path):
        img = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(img,channels=3)
        img = tf.image.resize(img,(64,64))
        img = img / 255.0
        return img

    def generateTrainTestImages(self,trainImages,testImages):
        trainHazy = tf.data.Dataset.from_tensor_slices([img[0] for img in trainImages]).map(lambda name: self.readimage(name))
        trainNormal = tf.data.Dataset.from_tensor_slices([img[1] for img in trainImages]).map(lambda name: self.readimage(name))
        trainData = tf.data.Dataset.zip((trainHazy,trainNormal)).shuffle(100).repeat().batch(8)
        testHazy = tf.data.Dataset.from_tensor_slices([img[0] for img in testImages]).map(lambda name: self.readimage(name))
        testNormal = tf.data.Dataset.from_tensor_slices([img[1] for img in testImages]).map(lambda name: self.readimage(name))
        testData = tf.data.Dataset.zip((testHazy,testNormal)).shuffle(100).repeat().batch(8)
        itr = tf.data.Iterator.from_structure(trainData.output_types,trainData.output_shapes)
        training = itr.make_initializer(trainData)
        testing = itr.make_initializer(testData)
        return training, testing, itr

    def generateExtensionTrainTestImages(self,trainImages,testImages):
        trainHazy = tf.data.Dataset.from_tensor_slices([img[0] for img in trainImages]).map(lambda name: self.readimage1(name))
        trainNormal = tf.data.Dataset.from_tensor_slices([img[1] for img in trainImages]).map(lambda name: self.readimage1(name))
        trainData = tf.data.Dataset.zip((trainHazy,trainNormal)).shuffle(100).repeat().batch(8)
        testHazy = tf.data.Dataset.from_tensor_slices([img[0] for img in testImages]).map(lambda name: self.readimage1(name))
        testNormal = tf.data.Dataset.from_tensor_slices([img[1] for img in testImages]).map(lambda name: self.readimage1(name))
        testData = tf.data.Dataset.zip((testHazy,testNormal)).shuffle(100).repeat().batch(8)
        itr = tf.data.Iterator.from_structure(trainData.output_types,trainData.output_shapes)
        training = itr.make_initializer(trainData)
        testing = itr.make_initializer(testData)
        return training, testing, itr

    def readImages(self,train_images,test_images):
        trainImages = []
        testImages = []
        for root, dirs, directory in os.walk(train_images):
            for j in range(len(directory)):
                name = os.path.basename(root)
                if 'Thumbs.db' not in directory[j]:
                    img = os.path.splitext(directory[j])[0]
                    path = "./"+root+"/"+directory[j]
                    trainImages.append([path,path])
                    path1 = "./Dataset/low/"+directory[j]
                    testImages.append([path1, path1])
                    print(path+" "+path1)
        '''            
        for root, dirs, directory in os.walk(test_images):
            for j in range(len(directory)):
                img = os.path.splitext(directory[j])[0]
                img = img.split("_")
                img = img[0]+"_"+img[1]
                path = "./"+root+"/"+directory[j]
                #trainImages.append([root+"/"+path,path])
                testImages.append([path,path])
        '''        
        return trainImages, testImages 
        
    
    
