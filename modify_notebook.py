import json

notebook_path = r"LAB 1\Lab12_CNN_KHARRAZ.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

nb['cells'][0]['source'][0] = "# Fruit Classification Using CNN\n"
nb['cells'][0]['source'][2] = "Fruit detection image dataset consist of Apple, Banana, Grape, Orange, Pineapple, and Watermelon images. The data is classified by the folders. Each folder contain fruit images organized in train, valid, and test sets. The dimension of images will be processed during loading. We will use the following steps to build a CNN model for fruit image classification.\n"

source_code = [
    "\n",
    "label = []       \n",
    "images_path = [] \n",
    "all_images = []  \n",
    "idx = 0          \n",
    "img_label = []   \n",
    "\n",
    "\n",
    "base_dir = 'Fruits-detection/train/images'\n",
    "fruit_classes = ['Apple', 'Banana', 'Grape', 'Orange', 'Pineapple', 'Watermelon']\n",
    "\n",
    "for img in os.listdir(base_dir):\n",
    "    if len(re.findall('.png',img.lower())) != 0 or len(re.findall('.jpg',img.lower())) != 0 or len(re.findall('.jpeg',img.lower())) != 0:\n",
    "        fruit_type = None\n",
    "        for fruit in fruit_classes:\n",
    "            if fruit.lower() in img.lower():\n",
    "                fruit_type = fruit\n",
    "                break\n",
    "        if fruit_type is None:\n",
    "            fruit_type = 'Unknown'\n",
    "        if fruit_type not in label and fruit_type != 'Unknown':\n",
    "            label.append(fruit_type)\n",
    "        img_path = os.path.join(base_dir, img)\n",
    "        all_images.append(img)\n",
    "        images_path.append(img_path)\n",
    "        img_label.append(fruit_type if fruit_type != 'Unknown' else os.path.basename(os.path.dirname(img_path)))\n",
    "\n",
    "            \n",
    "            \n",
    "                              \n",
    "    \n"
]

nb['cells'][2]['source'] = source_code

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Dataset paths modified")
