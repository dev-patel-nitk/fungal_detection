import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
# USE LEGACY ADAM FOR M1/M2/M3/M4 SPEED
from tensorflow.keras.optimizers.legacy import Adam 
import os

# --- CONFIG ---
BASE_DIR = 'fungal-detection/dataset'
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')

IMG_SIZE = (224, 224)
BATCH_SIZE = 32 
EPOCHS = 3      

# --- DATA GENERATORS ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True 
)

test_datagen = ImageDataGenerator(rescale=1./255)

print(f"Looking for data in: {os.path.abspath(TRAIN_DIR)}")

try:
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
except FileNotFoundError:
    print("ERROR: Still cannot find folders. Please ensure 'fungal-detection' exists.")
    exit()

# --- MODEL: MobileNetV2 (Transfer Learning) ---
input_tensor = Input(shape=(224, 224, 3))
base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=input_tensor)

base_model.trainable = False 

# Custom Head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# COMPILE WITH LEGACY OPTIMIZER (CRITICAL FOR M4 SPEED)
model.compile(optimizer=Adam(learning_rate=0.0001), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

# --- TRAIN ---
print("Starting Training on M4 Neural Engine...")
print(f"Num GPUs Available: {len(tf.config.list_physical_devices('GPU'))}")

model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator
)

# --- SAVE ---
model.save('mycoscan_model.h5')
print("Model saved as 'mycoscan_model.h5'")