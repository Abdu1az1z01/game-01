import json, numpy as np, cv2
from PIL import Image, ImageDraw
R={
 'hero':{'order':['body','back','head','gun'],'parts':{
   'back':{'poly':[(155,88),(166,110),(150,160),(140,196),(116,216),(40,252),(0,258),(0,224),(55,194),(100,181),(124,150),(130,104),(140,88)],'pivot':(148,98)},
   'head':{'poly':[(170,20),(242,20),(252,60),(238,86),(205,94),(178,87),(166,55)],'pivot':(205,92)},
   'gun':{'poly':[(240,70),(300,60),(330,38),(380,22),(434,10),(434,96),(330,120),(305,136),(256,132),(240,112)],'pivot':(248,102)}},
   'eyes':[(197,63,3.2,1.8),(209,63,3.2,1.8)],'tip':(432,48)},
 'orc':{'order':['arm2','body','head','club'],'parts':{
   'arm2':{'poly':[(400,150),(452,140),(478,250),(474,302),(418,304),(402,250)],'pivot':(425,160)},
   'head':{'poly':[(252,8),(322,4),(334,40),(328,90),(300,102),(268,98),(252,72),(246,35)],'pivot':(290,100)},
   'club':{'poly':[(148,158),(204,148),(218,200),(208,262),(192,292),(124,342),(84,404),(0,416),(0,296),(60,276),(138,248),(146,200)],'pivot':(195,172)}},
   'eyes':[(284,61,4.5,2.6),(301,60,4.5,2.6)]},
 'goblin':{'order':['body','head','hands'],'parts':{
   'head':{'poly':[(42,58),(108,14),(160,4),(244,8),(228,46),(202,72),(186,112),(152,132),(112,142),(94,122),(68,96)],'pivot':(142,132)},
   'hands':{'poly':[(0,84),(42,78),(82,118),(132,142),(152,182),(122,204),(80,192),(30,172),(0,152)],'pivot':(120,196)}},
   'eyes':[(133,67,6,4),(91,78,4.5,3)]},
 'dragon':{'order':['wingL','wingR','body','head'],'parts':{
   'wingL':{'poly':[(0,180),(30,90),(110,50),(210,28),(300,12),(312,40),(292,120),(272,170),(250,178),(200,192),(150,202),(80,252),(40,302),(18,302)],'pivot':(278,150)},
   'wingR':{'poly':[(448,100),(500,68),(540,52),(562,58),(602,88),(622,150),(644,252),(610,262),(560,232),(520,212),(472,202),(442,170),(440,130)],'pivot':(452,160)},
   'head':{'poly':[(298,58),(330,22),(370,6),(424,0),(434,40),(422,80),(402,112),(382,142),(350,148),(328,132),(308,112),(296,90)],'pivot':(385,150)}},
   'eyes':[(347,85,4,2.4)]},
}
out={}
for n,cfg in R.items():
    im=np.array(Image.open(f'tower-knight/www/img/{n}.webp').convert('RGBA'))
    H,W=im.shape[:2];body=im.copy();holes=np.zeros((H,W),np.uint8);meta={'w':W,'h':H,'order':cfg['order'],'parts':{}}
    for pn,p in cfg['parts'].items():
        m=Image.new('L',(W,H),0);ImageDraw.Draw(m).polygon(p['poly'],fill=255);m=np.array(m)
        part=im.copy();part[:,:,3]=(part[:,:,3].astype(int)*(m>0)).astype(np.uint8)
        ys,xs=np.where(part[:,:,3]>0);x0,y0,x1,y1=xs.min(),ys.min(),xs.max()+1,ys.max()+1
        Image.fromarray(part[y0:y1,x0:x1]).save(f'tower-knight/www/img/{n}_{pn}.webp','WEBP',quality=85,method=6)
        meta['parts'][pn]={'x':int(x0),'y':int(y0),'px':p['pivot'][0],'py':p['pivot'][1]}
        holes|=m
    # remove parts from body, inpaint near remaining body
    body[:,:,3]=np.where(holes>0,0,body[:,:,3])
    rgb=cv2.inpaint(np.ascontiguousarray(im[:,:,:3][:,:,::-1]),holes,5,cv2.INPAINT_TELEA)[:,:,::-1]
    remain=(body[:,:,3]>128).astype(np.uint8)
    near=cv2.dilate(remain,np.ones((15,15),np.uint8))
    fillA=cv2.inpaint(np.where(holes>0,0,im[:,:,3]).astype(np.uint8),holes,7,cv2.INPAINT_TELEA)
    fillA=(fillA*(near>0)).astype(np.uint8)
    sel=holes>0
    body[sel,:3]=rgb[sel];body[sel,3]=np.minimum(fillA[sel],255)
    Image.fromarray(body).save(f'tower-knight/www/img/{n}_body.webp','WEBP',quality=85,method=6)
    # lid colors
    meta['eyes']=[]
    for (ex,ey,rx,ry) in cfg['eyes']:
        c=im[int(ey-ry-2),int(ex)][:3]
        meta['eyes'].append([ex,ey,rx,ry,'#%02x%02x%02x'%tuple(int(v*.85) for v in c)])
    if 'tip' in cfg:meta['tip']=cfg['tip']
    out[n]=meta
    # reattach stray pieces of body to nearest part
    a=(body[:,:,3]>20).astype(np.uint8);num,lab,st,_=cv2.connectedComponentsWithStats(a,8)
    main=1+np.argmax(st[1:,cv2.CC_STAT_AREA])
    pm={}
    for pn,p in cfg['parts'].items():
        m=Image.new('L',(W,H),0);ImageDraw.Draw(m).polygon(p['poly'],fill=255);pm[pn]=cv2.distanceTransform((np.array(m)==0).astype(np.uint8),cv2.DIST_L2,5)
    extra={pn:np.zeros((H,W),bool) for pn in pm}
    for c in range(1,num):
        if c==main:continue
        sel=lab==c
        best=min(pm,key=lambda pn:pm[pn][sel].min())
        if pm[best][sel].min()<40: extra[best]|=sel
    for pn,ex in extra.items():
        if not ex.any():continue
        P=meta['parts'][pn];old=np.array(Image.open(f'tower-knight/www/img/{n}_{pn}.webp').convert('RGBA'))
        full=np.zeros((H,W,4),np.uint8);full[P['y']:P['y']+old.shape[0],P['x']:P['x']+old.shape[1]]=old
        full[ex]=body[ex];body[ex,3]=0
        ys,xs=np.where(full[:,:,3]>0);x0,y0,x1,y1=xs.min(),ys.min(),xs.max()+1,ys.max()+1
        Image.fromarray(full[y0:y1,x0:x1]).save(f'tower-knight/www/img/{n}_{pn}.webp','WEBP',quality=85,method=6)
        P['x'],P['y']=int(x0),int(y0)
    Image.fromarray(body).save(f'tower-knight/www/img/{n}_body.webp','WEBP',quality=85,method=6)
    # preview: body only on magenta
    bg=Image.new('RGBA',(W,H),(255,0,255,255));bg.alpha_composite(Image.fromarray(body));bg.convert('RGB').save(f'/tmp/body_{n}.png')
    # posed preview: assemble with rotation to check
    from PIL import Image as I
    canvas=I.new('RGBA',(W,H),(255,0,255,255))
    for L in meta['order']:
        if L=='body':canvas.alpha_composite(I.fromarray(body));continue
        P=meta['parts'][L];pi=I.open(f'tower-knight/www/img/{n}_{L}.webp').convert('RGBA');lay=I.new('RGBA',(W,H));lay.paste(pi,(P['x'],P['y']))
        lay=lay.rotate(12,center=(P['px'],P['py']),resample=I.BICUBIC);canvas.alpha_composite(lay)
    canvas.convert('RGB').save(f'/tmp/pose_{n}.png')
json.dump(out,open('/tmp/rig.json','w'))
print(json.dumps(out)[:600])
