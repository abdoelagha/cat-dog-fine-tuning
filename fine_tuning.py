import os
import tensorflow as tf
import numpy as np
dataset_path = os.path.join(os.path.dirname(__file__), "archive")

cats_path = os.path.join(dataset_path, "cats_set")
dogs_path = os.path.join(dataset_path, "dogs_set")

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split =0.2,
    subset="training",
    seed = 42 ,
    image_size = (224,224),
    batch_size =32 
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split = 0.2,
    subset="validation",
    seed = 42,
    image_size = (224,224),
    batch_size = 32
)

train_ds = train_ds.shuffle(1000)

fine_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top = False,
    weights="imagenet"
)

fine_model.trainable = False 

model = tf.keras.Sequential([
    fine_model,

    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(2,activation='softmax')
])

model.compile(
    optimizer= tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss = 'sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

img = tf.keras.utils.load_img("images.jfif", target_size=(224, 224))
img_array=tf.keras.utils.img_to_array(img)
img_array=tf.expand_dims(img_array,0)

predictions=model.predict(img_array)
class_names=['cat','dog']
print('The result:',class_names[np.argmax(predictions)])