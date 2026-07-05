import os
import matplotlib.pyplot as plt
import tensorflow as tf

def train_model(model, train_ds, val_ds, epochs=15, checkpoint_dir="checkpoints", model_name="food_freshness_model"):
    """
    Trains the Keras model using training and validation datasets.
    
    Args:
        model (tf.keras.Model): The compiled Keras model.
        train_ds (tf.data.Dataset): Training dataset.
        val_ds (tf.data.Dataset): Validation dataset.
        epochs (int): Number of epochs.
        checkpoint_dir (str): Directory where model checkpoints will be saved.
        model_name (str): Name for the checkpoint and model files.
        
    Returns:
        tf.keras.callbacks.History: Training history object containing loss/accuracy.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save weights as a standard .h5 or .keras model file
    checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.keras")
    
    # Set up callbacks
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        save_best_only=True,
        monitor="val_loss",
        mode="min",
        verbose=1
    )
    
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    print("Starting model training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint_cb, early_stopping_cb]
    )
    
    return history

def save_model(model, save_dir="models", model_name="food_freshness_model"):
    """
    Saves the complete final model to a file.
    
    Args:
        model (tf.keras.Model): Model to save.
        save_dir (str): Directory to save model in.
        model_name (str): Filename.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{model_name}_final.keras")
    model.save(save_path)
    print(f"Final model successfully saved to {save_path}")
    return save_path

def plot_history(history, save_path=None):
    """
    Plots training and validation loss and accuracy curves.
    
    Args:
        history (tf.keras.callbacks.History): History object returned by model.fit().
        save_path (str, optional): If provided, saves the plot to this file path.
    """
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    epochs_range = range(1, len(loss) + 1)

    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#2b5c8f', linewidth=2)
    if val_acc:
        plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#d95f02', linewidth=2)
    plt.title('Training and Validation Accuracy', fontsize=12, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='lower right')

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#2b5c8f', linewidth=2)
    if val_loss:
        plt.plot(epochs_range, val_loss, label='Validation Loss', color='#d95f02', linewidth=2)
    plt.title('Training and Validation Loss', fontsize=12, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Plot figure saved to {save_path}")
    plt.show()
