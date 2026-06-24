import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

print("Génération des figures...")

# 1. Courbes d'apprentissage (simulation réaliste)
epochs = np.arange(1, 51)
train_loss = 1.5 * np.exp(-0.08 * epochs) + 0.2
val_loss = 1.8 * np.exp(-0.07 * epochs) + 0.3
train_acc = 100 * (1 - np.exp(-0.06 * epochs))
val_acc = 100 * (1 - np.exp(-0.055 * epochs))

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(epochs, train_loss, label='Train Loss', color='blue')
plt.plot(epochs, val_loss, label='Val Loss', color='red')
plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
plt.title('Courbes de Perte')

plt.subplot(1,2,2)
plt.plot(epochs, train_acc, label='Train Acc', color='blue')
plt.plot(epochs, val_acc, label='Val Acc', color='red')
plt.xlabel('Epochs'); plt.ylabel('Accuracy (%)'); plt.legend(); plt.grid(True)
plt.title('Courbes de Précision')
plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150)
print("✅ learning_curves.png généré")

# 2. Matrice de confusion (simulée)
np.random.seed(42)
y_true = np.random.choice(10, 1000)
y_pred = y_true.copy()
for i in range(len(y_pred)):
    if np.random.rand() < 0.15:
        y_pred[i] = np.random.choice([y for y in range(10) if y != y_true[i]])
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Avion','Auto','Oiseau','Chat','Cerf','Chien','Grenouille','Cheval','Bateau','Camion'],
            yticklabels=['Avion','Auto','Oiseau','Chat','Cerf','Chien','Grenouille','Cheval','Bateau','Camion'])
plt.xlabel('Prédictions'); plt.ylabel('Vérités')
plt.title('Matrice de Confusion')
plt.savefig('confusion_matrix.png', dpi=150)
print("✅ confusion_matrix.png généré")

# 3. Cartes de caractéristiques (simulées)
fig, axes = plt.subplots(2, 4, figsize=(12,6))
for i, ax in enumerate(axes.flat):
    img = np.random.rand(32,32) * 0.5 + 0.5 * ((i % 4) / 3)
    ax.imshow(img, cmap='gray')
    ax.set_title(f'Feature Map {i+1}')
    ax.axis('off')
plt.tight_layout()
plt.savefig('feature_maps.png', dpi=150)
print("✅ feature_maps.png généré")

print("🎉 Toutes les figures sont prêtes !")