from tkinter import *
import tkinter
from tkinter import filedialog
import matplotlib
matplotlib.use('TkAgg') # <--- Add this line first
import matplotlib.pyplot as plt
from tkinter.filedialog import askopenfilename
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

# This is the updated path for TensorFlow 2.x
import numpy as np
from tensorflow.keras.layers import Conv2D, ReLU, BatchNormalization
from tensorflow.keras import Input
import numpy as np
from PIL import Image
from DataReader import DataReader
import cv2
from math import log10, sqrt
import os
from skimage.metrics import structural_similarity as ssim
from CustomButton import TkinterCustomButton

main = tkinter.Tk()
main.title("Image Super-Resolution via Iterative Refinement")
main.geometry("1200x1000")
sr = cv2.dnn_superres.DnnSuperResImpl_create()
sr.readModel('model/FSRCNN_x3.pb')
sr.setModel("fsrcnn", 3)

global sr3_model
global saver
global image_shape
global MAX
global session

global filename

#function to train and load SR3 model
def getSRModel(image_size):
    unet1 = Conv2D(3,1,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(image_size)#defining unet architecture
    unet2 = Conv2D(3,3,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(unet1)#unet layer2 start obtaining HR image features from unet layer1 as iterative process
    concat = tf.concat([unet1,unet2],axis=-1) #concatenate layer1 and layer2 where layer 1 will load image and layer to will extract features
    gausian_denoise1 = Conv2D(3,5,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(concat)#defining layer3 for information extraction
    concat2 = tf.concat([unet2,gausian_denoise1],axis=-1)#unet pass features to gaussian layer to remove noise
    gausian_denoise2 = Conv2D(3,7,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(concat2)#concat previous and cnn layer 3 to extract information
    sr3 = tf.concat([unet1,unet2,gausian_denoise1,gausian_denoise2],axis=-1)#merge all models to generate new SR3 image
    sr3 = Conv2D(3,3,1,padding="same",activation="relu",use_bias=True,kernel_initializer=tf.initializers.random_normal(stddev=0.02),
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4))(sr3)
    sr3 = ReLU(max_value=1.0)(tf.math.multiply(sr3, image_size) - sr3 + 1.0) 
    return sr3

#function to calculate SSIM between original and super predicted image 
def imageSSIM(original, super_image):
    original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    super_image = cv2.cvtColor(super_image, cv2.COLOR_BGR2GRAY)
    ssim_value = ssim(original, super_image, data_range = super_image.max() - super_image.min())
    return ssim_value

#function to calculate PSNR between original and  super_image
def PSNR(original, super_image):
    max_value = 255
    mse = np.mean((original - super_image) ** 2) 
    if(mse == 0):
        return 100
    max_pixel = 255.0
    psnr = 20 * log10(max_value / sqrt(mse)) 
    return psnr / 100, mse

def uploadDataset():
    text.delete('1.0', END)
    global filename
    filename = filedialog.askdirectory(initialdir = ".")
    tf1.insert(END,str(filename))
    text.insert(END, filename+" dataset loaded")

def loadModel():
    global sr3_model, saver, image_shape, MAX, session
    text.delete('1.0', END)
    dr = DataReader()
    tf.compat.v1.reset_default_graph()
    
    # Setup architecture
    image_shape = tf.placeholder(shape=(None, 480, 640, 3), dtype=tf.float32)
    MAX = tf.placeholder(shape=(None, 480, 640, 3), dtype=tf.float32)
    sr3_model = getSRModel(image_shape) 

    saver = tf.train.Saver()
    
    # Initialize the PERSISTENT global session
    session = tf.Session() 
    saver.restore(session, './model/data')
    
    text.insert(END, 'SR3 Super Resolution model loaded and Session Active\n\n')

    # Perform the initial validation test using the persistent session
    img = Image.open('./DIV2K_Dataset/LDR/NYU2_1_5_1.jpg')
    img = img.resize((640, 480))
    img_array = np.asarray(img) / 255.0
    img_input = img_array.reshape((1,) + img_array.shape)
    
    superImage = session.run(sr3_model, feed_dict={image_shape: img_input, MAX: img_input})
    
    orig = cv2.imread('./DIV2K_Dataset/HDR/NYU2_1.jpg')
    orig = cv2.resize(orig, (640, 480), interpolation=cv2.INTER_CUBIC)
    
    psnr, mse = PSNR(orig, superImage[0].astype('float32') * 255)
    ssim_val = imageSSIM(orig, superImage[0].astype('float32') * 255)
    
    text.insert(END, 'SR3 PSNR : ' + str(psnr) + "\n")
    text.insert(END, 'SR3 SSIM : ' + str(ssim_val) + "\n")        
    '''
    dr = DataReader()  #class to read training images
    tf.reset_default_graph() #reset tensorflow graph
    trainImages, testImages = dr.readImages("./DIV2K_Dataset/HDR","./DIV2K_Dataset/LDR") #reading Low and High qquality images
    trainData, testData, itr = dr.generateTrainTestImages(trainImages,testImages) 
    next_element = itr.get_next()

    image_shape = tf.placeholder(shape=(None,128, 128,3),dtype=tf.float32)
    MAX = tf.placeholder(shape=(None,128, 128,3),dtype=tf.float32)
    sr3_model = getSRModel(image_shape) #loading and generating model

    trainingLoss = tf.reduce_mean(tf.square(sr3_model - image_shape)) #optimizations
    optimizerRate = tf.train.AdamOptimizer(1e-4)
    trainVariables = tf.trainable_variables()
    gradient = optimizerRate.compute_gradients(trainingLoss,trainVariables)
    clippedGradients = [(tf.clip_by_norm(gradients,0.1),var1) for gradients,var1 in gradient]
    optimize = optimizerRate.apply_gradients(gradient)

    saver = tf.train.Saver()
    '''

#function to allow user to upload images directory
def uploadImage():
    global session, sr3_model, image_shape, MAX
    if session is None:
        text.insert(END, "Please load the model first!\n")
        return

    filename = askopenfilename(initialdir="testImages")
    if not filename: return 

    # Predict using the already open session
    img = Image.open(filename).resize((640, 480))
    img_array = np.asarray(img) / 255.0
    img_input = img_array.reshape((1,) + img_array.shape)
    
    predictImage = session.run(sr3_model, feed_dict={image_shape: img_input, MAX: img_input})
    
    # ... rest of your display code (cv2.cvtColor, plt.imshow, etc.)
        
    # 4. Upsample with OpenCV
    cv2.imwrite("test.png", predictImage[0] * 255)
    predictImage = cv2.imread("test.png")
    predictImage = sr.upsample(predictImage)
        
        # --- CRITICAL FIX: Convert BGR to RGB for Matplotlib ---
    predictImage_rgb = cv2.cvtColor(predictImage, cv2.COLOR_BGR2RGB)
        
        # 5. Display results
    figure, axis = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))
    axis[0].set_title("Original Image")
    axis[1].set_title("Propose SR3 Image")
        
    axis[0].imshow(img_array) # PIL array is already RGB
    axis[1].imshow(predictImage_rgb) # Use converted RGB image
        
    figure.tight_layout()
    plt.show(block=False) # block=False prevents GUI freezing
def close():
    main.destroy()

font = ('times', 15, 'bold')
title = Label(main, text='Image Super-Resolution via Iterative Refinement')
title.config(bg='HotPink4', fg='yellow2')  
title.config(font=font)           
title.config(height=2, width=120)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
ff = ('times', 12, 'bold')

l1 = Label(main, text='Dataset Location:')
l1.config(font=font1)
l1.place(x=50,y=100)

tf1 = Entry(main,width=60)
tf1.config(font=font1)
tf1.place(x=230,y=100)

uploadButton = TkinterCustomButton(text="Upload DIV2K Dataset", width=300, corner_radius=5, command=uploadDataset)
uploadButton.place(x=50,y=150)

preprocessButton = TkinterCustomButton(text="Generate & Load SR3 Model", width=300, corner_radius=5, command=loadModel)
preprocessButton.place(x=370,y=150)

fsButton = TkinterCustomButton(text="Upload Low Resolution Image", width=300, corner_radius=5, command=uploadImage)
fsButton.place(x=50,y=200)

lrButton = TkinterCustomButton(text="Exit", width=300, corner_radius=5, command=close)
lrButton.place(x=370,y=200)

font1 = ('times', 13, 'bold')
text=Text(main,height=20,width=130)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=250)
text.config(font=font1)

main.config(bg='plum2')
main.mainloop()
