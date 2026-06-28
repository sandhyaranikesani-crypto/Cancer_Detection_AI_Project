from PIL import Image
import torch
import torchvision.transforms as transforms

def process_image(path):

    transform = transforms.Compose([

        transforms.Resize((224,224)),

        transforms.ToTensor()

    ])

    image = Image.open(path).convert('RGB')

    image = transform(image)

    image = image.unsqueeze(0)

    return image