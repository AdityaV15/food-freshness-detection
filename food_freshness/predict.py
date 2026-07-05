import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

def load_saved_model(model_path):
    """
    Loads a saved Keras model from disk.
    
    Args:
        model_path (str): Path to the saved Keras model file (.keras).
        
    Returns:
        tf.keras.Model: Loaded Keras model.
    """
    return tf.keras.models.load_model(model_path)

def predict_image(model, image_path, img_size=(224, 224), class_names=None):
    """
    Predicts the freshness of a fruit or vegetable image.
    
    Args:
        model (tf.keras.Model): Trained Keras model.
        image_path (str): Path to the image file.
        img_size (tuple): Target resize size.
        class_names (list, optional): List of class names. Defaults to ['fresh', 'rotten'].
        
    Returns:
        tuple: (predicted_class_name, confidence, probabilities_dict)
    """
    if class_names is None:
        class_names = ["fresh", "rotten"]
        
    # Load and preprocess the image
    img = image.load_img(image_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension: shape (1, H, W, C)
    
    # Run inference (note: image scaling is built into the model architecture layers)
    preds = model.predict(img_array, verbose=0)
    pred_prob = preds[0][0]
    
    if len(class_names) == 2:
        # Binary classification mapping
        # Sort class names to match dataset order (fresh = 0, rotten = 1)
        sorted_classes = sorted(class_names)
        
        # pred_prob represents probability of the second class (index 1)
        if pred_prob >= 0.5:
            pred_class = sorted_classes[1]
            confidence = float(pred_prob)
        else:
            pred_class = sorted_classes[0]
            confidence = float(1.0 - pred_prob)
            
        prob_dict = {
            sorted_classes[0]: float(1.0 - pred_prob),
            sorted_classes[1]: float(pred_prob)
        }
    else:
        # Multiclass fallback just in case
        pred_idx = np.argmax(preds[0])
        pred_class = class_names[pred_idx]
        confidence = float(preds[0][pred_idx])
        prob_dict = {class_names[i]: float(preds[0][i]) for i in range(len(class_names))}
        
    return pred_class, confidence, prob_dict

def plot_prediction(image_path, pred_class, confidence, prob_dict):
    """
    Displays the image and a horizontal bar chart showing class probabilities.
    
    Args:
        image_path (str): Path to the query image.
        pred_class (str): Name of the predicted class.
        confidence (float): Confidence score (0 to 1).
        prob_dict (dict): Dictionary mapping class names to probability scores.
    """
    img = image.load_img(image_path)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Display the image
    ax1.imshow(img)
    ax1.axis("off")
    title_color = "#2ca02c" if pred_class == "fresh" else "#d62728"
    ax1.set_title(f"Prediction: {pred_class.upper()}\nConfidence: {confidence * 100:.2f}%", 
                  fontsize=12, fontweight="bold", color=title_color)
    
    # Display class probabilities as a horizontal bar chart
    classes = list(prob_dict.keys())
    probs = [prob_dict[c] * 100 for c in classes]
    
    # Establish green for fresh, red for rotten, default colors otherwise
    colors = []
    for c in classes:
        if c.lower() == "fresh":
            colors.append("#2ca02c")
        elif c.lower() == "rotten":
            colors.append("#d62728")
        else:
            colors.append("#1f77b4")
            
    bars = ax2.barh(classes, probs, color=colors, height=0.4)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Confidence (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Class Probabilities", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.5)
    
    # Label confidence values on the bars
    for bar in bars:
        width = bar.get_width()
        ax2.text(width + 2, bar.get_y() + bar.get_height() / 2, f"{width:.1f}%", 
                 va="center", ha="left", fontweight="bold", fontsize=10)
                 
    plt.tight_layout()
    plt.show()
