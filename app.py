"""
For whomeever looking at my code, everything written here is manually written
without any help from AI, I learnt it through papers and trainers. All the comments in the program are just for my reference
and for my learning purposes. Even though the AI code detectors says that its 90% AI well its not cause I like to keep the variable
names properly thats how i have been taught but somehow its called as AI work now
"""

from pypdf import PdfReader # for parsing the pdf
from fastapi import FastAPI, UploadFile # for connecting frontend with backend also to create a upload file
from fastapi.responses import FileResponse # for responses after uploading the file
from sentence_transformers import SentenceTransformer # for getting the embeddings of the chunks
import numpy as np # for storing the embdeddings in an array fromat

app = FastAPI() # calling FastAPI() so it can be used to get, post and etc
model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder="./model_cache") # downloading the model once and stored in cache for getting the embeddings of the chuks

@app.get("/") # root which automatically takes place
def frontend(): # function under root for showing the frontend
    return FileResponse("frontend.html") # overcomes json format and returns the actual frontend

# 1st task for my rag
@app.post("/extract_words") # for /extract_words api call
def extract_words(file: UploadFile): # UploadFile is a fastapi function to get the uploaded file contents
    message = "You have successfully uploaded your PDF" # default case
    if file.filename[-4:].lower() != ".pdf": # for checking if the uploaded file is pdf or not
        message = "This is not a PDF, please resubmit with pdf files." # error case
        return [message, [], 0] # sends pre output for non pdf files
    extracted = [] # for storing extracted_words
    extracted_words = PdfReader(file.file) # calls PdfReader for the file name called "file"
    for pages in extracted_words.pages: # looping for getting all the pages inside the pdf
        new_extract = pages.extract_text() or "\n" # extract the text if its there else just extract a empty next line
        extracted.append(new_extract) # self explanatory
    return [message, extracted, len(extracted_words.pages)] # returning the extracted words with the lengths of pages inside the pdf

def convert_extracted_into_chunks(extracted, chunk_max_size=200, chunk_overlap_allowance=40): 
    message = "no error" # for custom error for later purposes
    chunks = [] # it is the actual list of chunks that has to be returned
    if chunk_overlap_allowance >= chunk_max_size: # for checking if overlap is greater if it is, then we return a custom error
        message = "The chunk size is less than the chunk overlap size, hence the program failed. Please retu with proper numericals"
        return [message, chunks] # returning custom error with empty chunks
    words = " ".join(extracted).split() # to get the extracted_words
    step_size = chunk_max_size - chunk_overlap_allowance # allowed stepping size meaning to travel start with these steps because it is the size of the chunks we want
    start = 0 # starting point
    while start < len(words): # looping till the end
        end = start + chunk_max_size # end is the current start + max size to keep track of the window
        chunk_words = words[start:end] # the window of the current chunk
        chunk_text = " ".join(chunk_words) # all embedding models requires string and that string has to be continous.
        chunks.append(chunk_text.strip()) # no spaces allowed since it needs a single string with no space
        if end >= len(words): # if end is greater or equal to the length of the words that means we are at the end of the words and needs to stop so we break
            break
        start += step_size # incrementing with rescpect to step_size
    return [message, chunks] # returning the chunk with the error handling string

def create_embeddings(chunks): # for creating the embedings of the chunks which we generated in convert_extracted_into_chunks function
    if not chunks:
        return np.array([]) # return empty when there are no chunks found
    embed = model.encode(chunks, convert_to_numpy=True) # getting the embeddings of the chunks
    return embed # self explanatory




    
    


