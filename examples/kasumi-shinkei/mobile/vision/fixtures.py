"""Generate controlled inputs, deliberately unrelated to the filenames."""
from PIL import Image, ImageDraw, ImageFont
def case(pic, question):
    global number
    number+=1
    name=f'fixture{number}.ppm'
    pic.save(name)
    print(name,question,sep='\t')
number=0
for color in ('#0044ed','#ec2020'):
    pic=Image.new("RGB",(320,320),'white')
    ImageDraw.Draw(pic).ellipse((40,40,280,280),fill=color)
    case(pic,"Di che colore è il cerchio? Rispondi con una sola parola.")
for text in ('K97','Z42'):
    pic=Image.new("RGB",(448,224),'white')
    ImageDraw.Draw(pic).text((224,112),text,anchor='mm',fill='black',font=ImageFont.truetype("DejaVuSans-Bold.ttf",104))
    case(pic,"Trascrivi solo il codice visibile.")
for count in (2,4):
    pic=Image.new("RGB",(448,256),'white')
    draw=ImageDraw.Draw(pic)
    for i in range(count):
        x=224-55*count+i*110
        draw.rectangle((x+15,88,x+95,168),fill='green')
    case(pic,"Quanti quadrati vedi? Rispondi con una cifra.")
print("-\tDa una barra di 100 mm quanti pezzi da 30 mm posso ricavare senza considerare lo spessore del taglio? Rispondi con una cifra.")
print("-\tScrivi in ordine crescente questi numeri 9, 2, 5, 1. Usa solo cifre e spazi.")
