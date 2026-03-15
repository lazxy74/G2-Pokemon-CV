import os
from PIL import Image
from torchvision import transforms

modify = transforms.Compose([
    transforms.RandomRotation(15),  ## 随机旋转±15°
    transforms.RandomHorizontalFlip(p=0.5),  ## 50%概率水平翻转
    transforms.ColorJitter(brightness=0.2)  ## 随机调整亮度±20%
])

original_dir = "../Pokemon Data/Original/Images"
save_dir = "../Pokemon Data/Original/Ex-images"

for f in os.listdir(original_dir):
    img_path = os.path.join(original_dir, f)
    img = Image.open(img_path).convert('RGB')

    for i in range(3):
        mod_img = modify(img)
        save_name = f"{f.split('.')[0]}_mod{i}.png"
        mod_img.save(os.path.join(save_dir, save_name))

print(f"finish!")
