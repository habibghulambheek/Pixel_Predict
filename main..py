from tkinter import *
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
from tensorflow.keras.models import load_model
import tensorflow as tf
from tkinter import filedialog
from PIL import Image,ImageTk
import numpy as np
curr_dir  =  os.getcwd()
model = load_model(os.path.join(curr_dir,'My_model.keras'))
# *-------------------------- GUI --------------------------*
root = Tk()
root.title('PixelPredict')
root.iconbitmap('binary_number.ico')
root.configure(bg = "#f0f0f0")
root.resizable(False,False)
root.geometry('500x600')
# root.resizable(False, False)

canvas = Canvas(root,height=500, width=600)
canvas.pack(fill= BOTH, expand=  True)
rectangle_colors = ["#1e3d59", "#324a5f", "#f0f0f0"]
for  i, colour in enumerate(rectangle_colors):
    canvas.create_rectangle(0,i*200, 500, (i+1)*200, fill=colour, outline='')
mainFrame = Frame(canvas, bg = 'white')
mainFrame.place(relx=0.5, rely=0.5, anchor=CENTER, height=500, width=400)
    
# Title
title_label = Label(
    mainFrame,
    text="PixelPredict",
    font=("Helvetica", 22, "bold"),
    fg="#1e3d59",
    bg="white"
)
title_label.pack(pady=15)


preview_canvas = Canvas(mainFrame, bg='#f0f0f0',height=150, width=150, highlightthickness=0)
preview_canvas.pack(pady = 10)
preview_canvas.create_oval(5,5,145,145, fill="#e0e0e0",outline='')

 
result_label = Label(
    mainFrame,
    text="",
    font=("Helvetica", 20, "bold"),
    fg="#1e3d59",
    bg="white"
)
result_label.pack(pady=15)
preview_canvas.image = None
def upload_img():
    imagePath  =filedialog.askopenfilename(initialdir=os.path.join(curr_dir), filetypes=[("Image files", "*.jpg;*.jpeg;*.png"),("All files", "*.*")])
    if imagePath:
            img = Image.open(imagePath).resize((140,140))
            uploaded_img = ImageTk.PhotoImage(img)
            preview_canvas.image = uploaded_img
            preview_canvas.create_image(75,75,image = uploaded_img)
            result_label.config(text = '')
def detect_number():
    if preview_canvas.image ==  None:
        result_label.config(text = 'First upload a photo!')
        return
    
    img =  ImageTk.getimage(preview_canvas.image)
    grey_img =  img.convert('L')
    img_28 = grey_img.resize((28,28),Image.LANCZOS)

    vec_img =  np.array(img_28,dtype=np.uint8)
    # thresholding
    vec_img =(vec_img >= 128).astype(np.uint8) * 255
    # print(vec_img)
    
    vec_img = vec_img.reshape(1,-1) 
    
    
    prediction = tf.nn.sigmoid(model.predict(vec_img))
    confidence  =prediction[0][0]
    # print(prediction,type(prediction))

    # print("Exact value:", repr(prediction[0][0].numpy()))
    prediction = prediction.numpy()
    
    # print(prediction)  
    prediction = (prediction >=0.5).astype(int)
    if prediction == 0:
         confidence = 1-confidence
    confidence *= 100
    confidence = np.round(confidence,2)
    result_label.config(text = f'Predicted number {prediction[0][0]}\nConfidence: {confidence}%')
    
def on_enter(e):
    e.widget['background'] = '#324a5f'
def on_leave(e):
    e.widget['background'] = '#1e3d59'

upload_btn = Button(
    mainFrame,
    text="Upload Photo",
    bg="#1e3d59",
    fg="white",
    font=("Helvetica", 14, "bold"),
    relief=FLAT,
    padx=15,
    pady=12,
    cursor="hand2",
    command=upload_img
)
upload_btn.pack(pady=10, fill=X, padx=40)
upload_btn.bind('<Enter>',on_enter)
upload_btn.bind('<Leave>',on_leave)
detect_btn = Button(
    mainFrame,
    text = 'Detect Number',
    bg="#1e3d59",
    fg="white",
    font=("Helvetica", 14, "bold"),
    relief=FLAT,
    padx=15,
    pady=12,
    cursor="hand2",
    command=detect_number
)
detect_btn.pack(pady=10, padx = 40, fill=X)
detect_btn.bind('<Enter>',on_enter)
detect_btn.bind('<Leave>',on_leave)

# Footer
footer = Label(
    canvas,
    text="© 2025 PixelPredict\nDeveloped by Habib Ghulam Bheek",
    font=("Helvetica", 10),
    fg="#888888",
    bg="#f0f0f0"
)
footer.place(relx=0.5, rely=0.95, anchor=CENTER)
mainloop()