import tensorflow as tf
from tensorflow.keras import layers, Model
from .dataset import get_data_augmentation_pipeline

def build_model(input_shape=(224, 224, 3), use_augmentation=True, base_model_name="MobileNetV2"):
    """
    Builds a transfer learning Keras model for Food Freshness Detection (binary classification).
    
    Args:
        input_shape (tuple): Shape of the input images.
        use_augmentation (bool): If True, prepends data augmentation layers.
        base_model_name (str): Name of the pre-trained Keras model. Supported: 'MobileNetV2', 'ResNet50'.
        
    Returns:
        tuple: (full_model, base_model)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    x = inputs
    
    # 1. Apply Data Augmentation (active during training only)
    if use_augmentation:
        x = get_data_augmentation_pipeline()(x)
        
    # 2. Base Model & Preprocessing
    if base_model_name == "MobileNetV2":
        # MobileNetV2 expects values in [-1, 1]
        x = layers.Rescaling(1./127.5, offset=-1.0, name="preprocess_mobilenet")(x)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
    elif base_model_name == "ResNet50":
        # ResNet50 expects inputs processed by resnet50.preprocess_input
        # In Keras we can use a lambda layer to perform the preprocess_input
        x = layers.Lambda(tf.keras.applications.resnet50.preprocess_input, name="preprocess_resnet")(x)
        base_model = tf.keras.applications.ResNet50(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
    else:
        raise ValueError(f"Base model '{base_model_name}' is not supported. Choose 'MobileNetV2' or 'ResNet50'.")
        
    # Freeze the base model by default (feature extraction phase)
    base_model.trainable = False
    
    # Feature extraction
    x = base_model(x, training=False)
    
    # 3. Classification Head
    x = layers.GlobalAveragePooling2D(name="global_avg_pooling")(x)
    x = layers.Dropout(0.2, name="classifier_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="predictions")(x)
    
    # Construct complete Keras model
    model = Model(inputs, outputs, name=f"FoodFreshness_{base_model_name}")
    
    return model, base_model

def compile_model(model, learning_rate=1e-4):
    """
    Compiles the model with Adam optimizer, binary crossentropy loss, and accuracy metrics.
    
    Args:
        model (tf.keras.Model): The model to compile.
        learning_rate (float): Initial learning rate for Adam.
        
    Returns:
        tf.keras.Model: Compiled model.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"]
    )
    return model

def setup_fine_tuning(model, base_model, fine_tune_at=100, learning_rate=1e-5):
    """
    Unfreezes the top layers of the base model for fine-tuning.
    
    Args:
        model (tf.keras.Model): The complete model.
        base_model (tf.keras.Model): The base pre-trained model inside.
        fine_tune_at (int): The index of the layer in the base model to start fine-tuning from.
        learning_rate (float): A lower learning rate for fine-tuning to prevent destroying weights.
        
    Returns:
        tf.keras.Model: Recompiled model ready for fine-tuning.
    """
    # Unfreeze the base model
    base_model.trainable = True
    
    # Freeze all layers before the 'fine_tune_at' layer
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
        
    # Recompile model with a lower learning rate
    model = compile_model(model, learning_rate=learning_rate)
    return model
