import sys
from pathlib import Path
import numpy as np
import traceback

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from processors.ensemble_classifier import EnsembleClassifier

classifier = EnsembleClassifier()
classifier.initialize_classifiers()

# 3816 features
X_train = np.random.rand(50, 3816)
y_train = np.random.randint(0, 8, 50)

print("Calling train on ensemble classifier:")
success = classifier.train(X_train, y_train)
print(f"Train returned: {success}")
