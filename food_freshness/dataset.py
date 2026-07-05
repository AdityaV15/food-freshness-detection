import os
import tensorflow as tf
from tensorflow.keras import layers

def get_data_augmentation_pipeline():
    """
    Creates a Keras Sequential model containing standard image augmentation layers
    appropriate for food freshness classification.
    
    Returns:
        tf.keras.Sequential: Keras Sequential model for augmentation.
    """
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", name="aug_flip"),
        layers.RandomRotation(0.15, name="aug_rotation"),
        layers.RandomZoom(0.15, name="aug_zoom"),
        layers.RandomContrast(0.1, name="aug_contrast"),
    ], name="data_augmentation")

def get_datasets(data_dir, img_size=(224, 224), batch_size=32, validation_split=0.2, seed=42):
    """
    Loads and prepares TensorFlow image datasets for training and validation.
    Supports both a single directory (using validation_split) and split directories
    (train/val).
    
    Args:
        data_dir (str): Path to the dataset directory.
        img_size (tuple): Target height and width for resizing images.
        batch_size (int): Size of batch.
        validation_split (float): Ratio of images to use for validation if directory is single.
        seed (int): Random seed for reproducibility.
        
    Returns:
        tuple: (train_dataset, validation_dataset, class_names)
    """
    data_dir = os.path.abspath(data_dir)
    
    # Check if there are separate train/val (or train/validation) folders
    train_path = None
    val_path = None
    
    possible_train_dirs = ["train", "training"]
    possible_val_dirs = ["val", "validation", "valid"]
    
    for d in possible_train_dirs:
        p = os.path.join(data_dir, d)
        if os.path.isdir(p):
            train_path = p
            break
            
    for d in possible_val_dirs:
        p = os.path.join(data_dir, d)
        if os.path.isdir(p):
            val_path = p
            break

    if train_path and val_path:
        print(f"Found split folders:\n - Train: {train_path}\n - Val: {val_path}")
        
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_path,
            labels="inferred",
            label_mode="binary", # binary classification (fresh vs rotten)
            image_size=img_size,
            batch_size=batch_size,
            seed=seed,
            shuffle=True
        )
        
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_path,
            labels="inferred",
            label_mode="binary",
            image_size=img_size,
            batch_size=batch_size,
            seed=seed,
            shuffle=False
        )
        class_names = train_ds.class_names
    else:
        print(f"Loading data from single directory: {data_dir} with validation_split={validation_split}")
        
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=validation_split,
            subset="training",
            labels="inferred",
            label_mode="binary",
            image_size=img_size,
            batch_size=batch_size,
            seed=seed,
            shuffle=True
        )
        
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=validation_split,
            subset="validation",
            labels="inferred",
            label_mode="binary",
            image_size=img_size,
            batch_size=batch_size,
            seed=seed,
            shuffle=False
        )
        class_names = train_ds.class_names
        
    print(f"Detected classes: {class_names}")
    
    # Configure performance optimization
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds, class_names
