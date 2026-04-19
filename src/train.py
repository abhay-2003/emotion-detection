import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# =========================
# 📁 PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "dataset/train")
TEST_DIR = os.path.join(BASE_DIR, "dataset/test")
MODEL_PATH = os.path.join(BASE_DIR, "models/emotion_model.h5")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "models/class_indices.json")

# =========================
# ⚙️ PARAMETERS
# =========================
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 20

# =========================
# 📊 DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# =========================
# 💾 SAVE CLASS MAPPING
# =========================
class_indices = train_data.class_indices
with open(CLASS_MAP_PATH, "w") as f:
    json.dump(class_indices, f)

print("✅ Class mapping:", class_indices)

# =========================
# 🧠 MODEL (MobileNetV2)
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(96, 96, 3)
)

# =========================
# 🔹 PHASE 1 (Freeze base)
# =========================
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(7, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n🚀 Phase 1 Training (Feature Extraction)")
history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_PHASE1
)

# =========================
# 🔹 PHASE 2 (Fine-tuning)
# =========================
print("\n🔥 Phase 2 Training (Fine-tuning)")

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
early_stop = EarlyStopping(patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(patience=3, factor=0.2)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_PHASE2,
    callbacks=[early_stop, reduce_lr, checkpoint]
)

# =========================
# 🧪 EVALUATE
# =========================
loss, acc = model.evaluate(test_data)
print(f"\n🎯 Final Test Accuracy: {acc:.4f}")

# =========================
# 💾 SAVE MODEL
# =========================
model.save(MODEL_PATH)

print("\n✅ Model saved successfully!")
print("🎉 Training complete!")