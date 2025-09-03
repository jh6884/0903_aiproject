from paddleocr import PaddleOCR
import cv2, random
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 번역 모델 불러오기
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-3.3B")
tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-3.3B")


# PaddleOCR 인스턴스 초기화
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False)

# 바운딩박스 선 색 결정 함수
def color_sel():
    r = random.randrange(0,256)
    g = random.randrange(0,256)
    b = random.randrange(0,256)
    return (r,g,b)

# 이미지 OCR 함수
def OCR_prediction(image):
    # if not image:
    #     return image, "please upload image"
    # 이미지에 대해 OCR 추론 실행
    result = ocr.predict(input=image)
    for res in result:
        for i in range(len(res['rec_polys'])):
            tlX = int(res['rec_polys'][i][0][0])
            tlY = int(res['rec_polys'][i][0][1])
            trX = int(res['rec_polys'][i][1][0])
            trY = int(res['rec_polys'][i][1][1])
            blX = int(res['rec_polys'][i][3][0])
            blY = int(res['rec_polys'][i][3][1])
            brX = int(res['rec_polys'][i][2][0])
            brY = int(res['rec_polys'][i][2][1])
            pts = ((tlX, tlY), (trX, trY), (brX, brY), (blX, blY))
            topLeft = pts[0]
            topRight = pts[1]
            bottomRight = pts[2]
            bottomLeft = pts[3]
            line_color = color_sel()
            cv2.line(image, topLeft, topRight, line_color, 2)
            cv2.line(image, topRight, bottomRight, line_color, 2)
            cv2.line(image, bottomRight, bottomLeft, line_color, 2)
            cv2.line(image, bottomLeft, topLeft, line_color, 2)

    
    t_text = ''
    for texts in res['rec_texts']:
        t_text += texts
    model_inputs = tokenizer(t_text, return_tensors="pt").to(model.device)
    gen_tokens = model.generate(**model_inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids("kor_Hang"))
    gen_text = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)[0]
    return image, res['rec_texts'], gen_text

'''
# 결과 시각화 및 JSON 결과 저장
for res in result:
    print(res['rec_texts'])
    # res.save_to_img("output")
    # res.save_to_json("output")
'''

# Gradio 블록 생성
with gr.Blocks() as demo:
    gr.Markdown("Text Image Translator")
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Upload Image")
            submit_btn = gr.Button("Submit")
        
    
        with gr.Column():
            result = gr.Image(label="Result Image")
            text = gr.Text(label="Predicted Texts")
            text_translated = gr.Text(label="Translated Texts")
            gr.on(
                triggers=submit_btn.click,
                fn=OCR_prediction,
                inputs=image,
                outputs=[result, text, text_translated]
            )

demo.launch()