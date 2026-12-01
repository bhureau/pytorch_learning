import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from torchvision import transforms
from Chapitre_5.data_setup import create_dataloaders

# Shared by training and prediction: new images must be transformed exactly like the training ones
simple_transform = transforms.Compose([
    transforms.Resize((224, 224)), # 1. Reshape all images to 224x224 (though some models may require different sizes)
    transforms.ToTensor(), # 2. Turn image values to between 0 & 1
    transforms.Normalize(mean=[0.485, 0.456, 0.406], # 3. A mean of [0.485, 0.456, 0.406] (across each colour channel)
                         std=[0.229, 0.224, 0.225]) # 4. A standard deviation of [0.229, 0.224, 0.225] (across each colour channel),
])

train_dir = "data/pizza_steak_sushi/train"
test_dir = "data/pizza_steak_sushi/test"


def new_dataloaders():
    train_dataloader, test_dataloader, class_names = create_dataloaders(train_dir=train_dir,
                                                                        test_dir=test_dir,
                                                                        transform=simple_transform, # resize, convert images to between 0 & 1 and normalize them
                                                                        batch_size=32) # set mini-batch size to 32

    return train_dataloader, test_dataloader, class_names
