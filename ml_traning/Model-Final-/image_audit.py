from PIL import Image
import os, collections

if __name__=='__main__':
    folder='images_dataset'
    sizes=collections.Counter()
    corrupt=0
    for fname in os.listdir(folder):
        path=os.path.join(folder,fname)
        try:
            with Image.open(path) as img:
                sizes[img.size]+=1
        except Exception as e:
            corrupt+=1
    print('total files', len(os.listdir(folder)))
    print('corrupt or unreadable', corrupt)
    print('top sizes', sizes.most_common(10))
