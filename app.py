from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration ,T5Tokenizer
import torch 
import re
from fastapi.templating import Jinja2Templates # ui
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# initiallize our fastapi app 
app  = FastAPI(title = "Text Summarizer App" ,description ="Text summarization using T5" , version ="1.0")



# model and tokenization 
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")



# device 
if torch.cuda.is_available():
  device = torch.device("cuda")
else:
  device = torch.device("cpu")
print("device:" , device)
model.to(device)


#templeting 
templets = Jinja2Templates(directory=".")



# input schema for the dialogue = string
class DialogueInput(BaseModel):
  
  dialogue :str

#clean data fucntion 

def clean_data(text):

  text = re.sub(r"\r\n"," ",text)# lines
  text = re.sub(r"\s+"," ",text)# space
  text = re.sub(r"<.*?>"," ",text)# html tags
  text = text.strip().lower()
  return text


# sumrization 
def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_data(dialogue) # clean

    # tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # generate the summary => token ids
    model.to(device)
    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )

    # decoded our output
    summary = tokenizer.decode(targets[0], skip_special_tokens=True) # EOS, SEP
    return summary


# api end point 

# post/

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
  summary = summarize_dialogue(dialogue_input.dialogue)
  return{"summary": summary}


# get/
@app.get("/",response_class=HTMLResponse)
async def home(request: Request):
    return templets.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )