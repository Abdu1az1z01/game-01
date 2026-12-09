import sys
from rembg import remove, new_session
from PIL import Image
s=new_session(sys.argv[1])
for n in ['hero','orc','goblin','dragon','princess']:
    im=Image.open(f'art/{n}.jpg').convert('RGB')
    im.thumbnail((1400,1400))
    out=remove(im,session=s)
    out.save(f'art/{n}_cut.png'); print(n,out.getbbox())
