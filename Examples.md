## Examples

Here we show some examples good/bad examples for a set of queries.

For each query we show the gold answer and generated answer along side and explanation describing the differences.

## Good examples

**1) Query** 

query_id: 76501723

Need some help. I have the following json content in a file and would like to use langchain.js and gpt to parse , store and answer question such as for example: 

"find me jobs with 2 year experience" ==> should return a list "I have knowledge in javascript find me jobs" ==> should return the jobs pbject I use langchain json loader and I see the file is parse but it say that it find 13 docs . 

There is only be 3 docs in file . Is the json structure not correct? Here is snippet of my parse code 
const loader = new DirectoryLoader(docPath, { ".json": (path) => new JSONLoader(path), }); 
const docs = await loader.load(); 
console.log(docs); 
console.log(docs.length); 

Here is my input data 

[ { "jobid":"job1", "title":"software engineer" "skills":"java,javascript", "description":"this job requires a associate degrees in CS and 2 years experience" }, { "jobid":"job2", "skills":"math, accounting, spreadsheet", "description":"this job requires a degrees in accounting and 2 years experience" }, { "jobid":"job3", "title":"programmer" "skills":"java,javascript,cloud computing", "description":"this job requires a ,master degrees in CS and 3 years experience" } ] 

OUTPUT [ Document { pageContent: 'job1', metadata: { source: 'langchain-document-loaders-in-node-js/documents/jobs.json', line: 1 } }, Document { pageContent: 'software engineer', metadata: { source: 'langchain-document-loaders-in-node-js/documents/jobs.json', line: 2 } }, Document { pageContent: 'java,javascript', metadata: { source: 'langchain-document-loaders-in-node-js/documents/jobs.json', line: 3 } }, Document { pageContent: 'this job requires a associate degrees in CS and 2 years experience', metadata: { source: 'langchain-document-loaders-in-node-js/documents/jobs.json', line: 4 } }, Document { pageContent: 'job2', metadata: { source: 'langchain-document-loaders-in-node-js/documents/jobs.json', line: 5 } }, ...

**gold answer**

Your JSON contains a Javascript array of three Javascript objects. Two of them have four properties, and one has three. All the properties have text strings for values. It looks like your parser pulls each property into one of its Documents. You need to find a way to tell your parser that each Javascript object is one of its Documents.

**generated answer**

`JSONLoader` does not treat each top-level array element as one job document. With no JSON pointers, LangChain.js extracts every string it finds and creates a separate `Document` for each string—so values such as `job1`, `software engineer`, the skills, and the description become separate documents. That explains why the count is not the number of job objects. In the data shown, there are 11 string values, not 3; if the actual load returns 13, check whether the directory contains additional `.json` files, since `DirectoryLoader` combines documents from all matching files. Also, the JSON as pasted is invalid: add commas after the `title` values for `job1` and `job3`. As pasted, `JSON.parse` should fail, so the file that produced the displayed output may differ from the snippet. For job search where you want to return complete job objects, create one LangChain `Document` per job rather than indexing each property as a separate document. For example, parse the array and use each serialized job object as `pageContent`, with `jobid` in `metadata`; then add those documents to a vector store and retrieve relevant documents for a query. LangChain’s retrievers return an array of `Document`s, but the supplied docs do not cover how to guarantee exact matching or return a structured list for criteria such as “2 year experience.”

**Explanation**

The two answers propose the same fix. The gold answer says to tell the parser that each object is one Document. The generated answer gives the concrete version of that: parse the array and create one Document per job, using the serialized job object as pageContent and jobid as metadata.

---

**2) Query** 

query_id: 77844073

I wanted to add additional metadata to the documents being embedded and loaded into Chroma.
I'm unable to find a way to add metadata to documents loaded using
Chroma.from_documents(documents, embeddings)
For example, imagine I have a text file having details of a particular disease, I wanted to add species as a metadata that is a list of all species it affects.
As a round-about way I loaded it in a chromadb collection by adding required metadata and persisted it
client = chromadb.PersistentClient(path="chromaDB")

collection = client.get_or_create_collection(name="test",
                                             embedding_function=openai_ef,
                                             metadata={"hnsw:space": "cosine"})

collection.add(
     documents=documents,
     ids=ids,
     metadatas=metadata
)

This was the result,
collection.get(include=['embeddings','metadatas'])

Output:

{'ids': ['id0',
'id1',
'embeddings': [[-0.014580891467630863,
0.0003901976451743394,
0.00793908629566431,
-0.027648288756608963,
-0.009689063765108585,
0.010222840122878551,
-0.00946609303355217,
-0.002771923551335931,
-0.04675614833831787,
-0.02056729979813099,
0.014364678412675858,
...
{'species': 'XYZ', 'source': 'Flu.txt'},
{'species': 'ABC', 'source': 'Common_cold.txt'}],
'documents': None,
'uris': None,
'data': None}

Now I tried loading it from the directory persisted in the disk using Chroma.from_documents()
db = Chroma(persist_directory="chromaDB", embedding_function=embeddings)

But I don't see anything loaded. db.get() results in this,
db.get(include=['metadatas'])

Output:

{'ids': [],
'embeddings': None,
'metadatas': [],
'documents': None,
'uris': None,
'data': None}

Please help. Need to load metadata to the files being loaded.


**gold answer**

Found the answer myself.
I haven't mentioned the collection name while loading.
Instead of doing this,
db = Chroma(persist_directory="chromaDB", embedding_function=embeddings)

Do this
db = Chroma(persist_directory="chromaDB", embedding_function=embeddings, collection_name = 'your_collection_name')

In my case, the collection name is 'test'.

**generated answer**

Yes—`Chroma.from_documents` gets per-document metadata from each `Document.metadata`. Build the documents with that metadata, then pass them to `from_documents`:

```python
from langchain_core.documents import Document
from langchain_chroma import Chroma

# Populate one Document per text/chunk; keep the metadata aligned with it.
docs = [
    Document(
        page_content="Disease details...",
        metadata={"species": "XYZ", "source": "Flu.txt"},
    ),
]

db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="test",
    persist_directory="chromaDB",
)
```

`from_documents` forwards each document's metadata to Chroma. For your existing persisted collection, **don't use `from_documents` to load it again**: initialize the wrapper against the existing collection, using the same directory and collection name:

```python
db = Chroma(
    collection_name="test",
    persist_directory="chromaDB",
    embedding_function=embeddings,
)

print(db.get(include=["metadatas"]))
```

Without `collection_name="test"`, the LangChain wrapper uses its default collection name, so it won't be looking at the collection you created as `test`.

One caveat: the supplied documents show metadata being passed through, but do not establish that a Python list is a supported Chroma metadata value. The integration code notes that unsupported/complex metadata values can raise a `ValueError`. The documents don't specify how to represent a species list; verify that value's supported format for your Chroma version before storing it as a list.

**Explanation**

the key fix is the same, but the first one includes extra guidance that the second doesn't.

- The first answer covers more. It also explains how to attach per-document metadata using Document(..., metadata={...}) with from_documents, warns against calling from_documents again just to load an existing collection, and adds a caveat that a Python list may not be a supported Chroma metadata value (worth checking if you planned to store a list of species).
- The second answer is narrower. It only addresses the loading problem, which is the thing that actually fixed your issue.

---
**3) Query** 

query_id: 76405986

I tried executing a langchain agent. I want to save the output from verbose into a variable, but all I can access from the agent.run is only the final answer.
How can I save the verbose output to a variable so that I can use later?
My code:
import json
from langchain.agents import load_tools
from langchain.agents import initialize_agent
from langchain.agents import AgentType
from langchain.llms import OpenAI
from langchain.agents import Tool
from langchain.utilities import PythonREPL

llm = OpenAI(temperature=0.1)

Define Tools

python_repl = PythonREPL()

tools = load_tools(["python_repl", "llm-math"], llm=llm)

agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True)

response = agent.run("What is 3^2. Use calculator to solve.")

I tried accessing the response from the agent, but it's only the final answer instead of the verbose output.
printing response gives only 9. But I would like the verbose process like:
> Entering new AgentExecutor chain...
 I need to use the calculator to solve this.
Action: Calculator
Action Input: 3^2
Observation: Answer: 9
Thought: I now know the final answer.
Final Answer: 9


**Gold answer**

I don't find any API to save verbose output as a variable.
However, I think an alternative solution to the question can be achieved by access intermediate steps in this link.
That is set return_intermediate_steps=True,
agent = initialize_agent(
  tools, 
  llm,
  agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, 
  verbose=True,
  return_intermediate_steps=True
)

and use response = agent({"input":"What is 3^2. Use calculator to solve"}) instead of agent.run.
Finally, you can access the intermediate steps in  response["intermediate_steps"]
Hope this will help.


**Generated answer**

`agent.run()` returns only the final answer. To keep the agent’s structured tool/action history, enable `return_intermediate_steps=True` and use `invoke()`:

```python
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    return_intermediate_steps=True,
)

result = agent.invoke({"input": "What is 3^2. Use calculator to solve."})
answer = result["output"]
steps = result["intermediate_steps"]
```

`steps` contains the agent actions and their outcomes, which you can process later. The supplied docs don’t explain how to capture the exact formatted `verbose=True` console transcript into a string variable; `intermediate_steps` is the documented way to access the underlying execution steps.


**Explanation**

They share the same core idea:

- Both say there's no direct API to capture the verbose=True console output as a variable.
- Both suggest return_intermediate_steps=True as the workaround.
- Both read the steps from ["intermediate_steps"] on the result.
The agent setup code is identical.

---

## Bad examples

**1) Query** 

query_id: 77328508

I am retrieving the results from my internal Db but for this example I have added an open URL. I am using Azure openai and langchain in conjunction to build this retrieval engine. I checked in the Azure Portal that deployment is successful and i am able to run in a stand alone prompt.
The last query throws this error:

InvalidRequestError: Must provide an 'engine' or 'deployment_id' parameter to create a <class 'openai.api_resources.completion.Completion'>.

Since we can see I have already supplied a deployment_id above. What am I missing?
Here is the entire code
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader
from langchain.document_loaders import DirectoryLoader  
loader= TextLoader(r'./RawText.txt', encoding='utf-8')
documents = loader.load()    
text_splitter= RecursiveCharacterTextSplitter(chunk_size= 70, chunk_overlap=0)
texts= text_splitter.split_documents(documents)

#create the DB
    persist_directory = 'db'
#embedding= OpenAIEmbeddings()
   embeddings = OpenAIEmbeddings(deployment="text-embedding-ada-002",model="text-embedding-ada-002", chunk_size = 1)
   vectordb= Chroma.from_documents(documents=texts,
                               embedding=embeddings,
                               persist_directory=persist_directory)

Post this I am creating a retriever as below:
  vectordb= Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    retriever= vectordb.as_retriever()
    docs=retriever.get_relevant_documents("Databricks")

#Creating a Chain:
 from langchain.chains import RetrievalQA
 import openai

#Specify the name of the engine you want to use
engine = "test_chat"
qa_chain=RetrievalQA.from_chain_type(llm=OpenAI(),
                                chain_type="stuff",
                                retriever= retriever,
                                return_source_documents=True)

#test_chat here for reference is text-embedding-ada-002
#Cite Source
def process_llm_responses(llm_response):
print(llm_response['result'])
print('\n\nSources:')
for source in llm_response["source_documents"]:
    print(source.metadata["source"])

#full retrieval in process
query = "What is A medallion architecture"
llm_response= qa_chain(query)
process_llm_responses


**Gold answer**

Since not knowing your langchain version, first check with below code
embeddings = OpenAIEmbeddings(deployment="text-embedding-ada-002",model="text-embedding-ada-002",engine="text-embedding-ada-002", chunk_size = 1)

If the above code doesn't work you try for below
 embeddings = OpenAIEmbeddings(deployment="text-embedding-ada-002",model="text-embedding-ada-002",openai_api_type='azure', chunk_size = 1)

**Generated answer**

`engine = "test_chat"` is only a Python variable here; it is never passed to the model. The chain is built with `llm=OpenAI()`, which initializes the regular OpenAI completion model, so its Azure request has no deployment/engine parameter.

Use LangChain’s Azure completion wrapper and pass the **completion model’s deployment name** to it, for example:

```python
from langchain_community.llms import AzureOpenAI

llm = AzureOpenAI(deployment_name="your-completion-deployment")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
)
```

Set the Azure endpoint, API key, and API version as required by your setup. Also, your comment says `test_chat` refers to `text-embedding-ada-002`; that is the embedding deployment you configured for `OpenAIEmbeddings`, not the completion deployment to use for `RetrievalQA`. Use a deployment intended for text completions (or, if you deployed a chat model, use the Azure chat-model integration instead).

**Explanation**

They answer different problems.

- The first answer is about configuring OpenAIEmbeddings for Azure. It gives two code variants depending on your LangChain version, and both pass the embedding deployment name (text-embedding-ada-002). The second variant adds openai_api_type='azure'. The issue is how the embeddings object connects to Azure.

- The second answer is about the LLM in a RetrievalQA chain. It says the engine = "test_chat" variable is never passed to anything, and that llm=OpenAI() creates a plain OpenAI client with no Azure deployment parameter. The fix is to use AzureOpenAI(deployment_name=...) with a deployment for a completion model (or the Azure chat-model class if you deployed a chat model). The issue is how the language model connects to Azure.

---

**2) Query**

query_id: 76400798

I have a simple Langchain chatbot using GPT4ALL that's being run in a singleton class within my Django server.
Here's the simple code:
gpt4all_path = './models/gpt4all_converted.bin'
llama_path = './models/ggml_model_q4_0.bin'

embeddings = LlamaCppEmbeddings(model_path=llama_path)

print("Initializing Index...")
vectordb = FAISS.from_documents(docs, embeddings)
print("Initialzied Index!!!")

This code runs fine when used inside the manage.py shell separately but the class instantiation fails to create a FAISS index with the same code. It keeps printing the llama_print_timings   43000ms with the ms increasing on every print message.
Can someone help me out?

**Gold answer**

The answer was to use Chroma instead of FAISS for some reason. I still don't understand it because it honestly doesn't make sense but it works. I'll update this answer when I can and when I really figure it out but for those who run into something similar in the future and can't find a solution, try Chroma instead of FAISS.

**Generated answer**

The supplied code uses `LlamaCppEmbeddings` for indexing; the `gpt4all_path` is not used in the snippet. `LlamaCppEmbeddings` loads the model with `embedding=True`, and its `embed_documents` method calls `create_embedding`. `FAISS.from_documents` embeds the documents first and only then initializes the FAISS store. So the increasing `llama_print_timings` output points to investigating the embedding stage, rather than proving FAISS itself is stuck.

To isolate it, time `embeddings.embed_documents([doc.page_content for doc in docs])` separately from index construction. Also note `LlamaCppEmbeddings` defaults `verbose=True`; setting `verbose=False` can silence verbose model output, but by itself does not address slow embedding. If you are rebuilding the sameThe supplied code uses `LlamaCppEmbeddings` for indexing; the `gpt4all_path` is not used in the snippet. `LlamaCppEmbeddings` loads the model with `embedding=True`, and its `embed_documents` method calls `create_embedding`. `FAISS.from_documents` embeds the documents first and only then initializes the FAISS store. So the increasing `llama_print_timings` output points to investigating the embedding stage, rather than proving FAISS itself is stuck.

To isolate it, time `embeddings.embed_documents([doc.page_content for doc in docs])` separately from index construction. Also note `LlamaCppEmbeddings` defaults `verbose=True`; setting `verbose=False` can silence verbose model output, but by itself does not address slow embedding. If you are rebuilding the same index each time the Django process starts, FAISS supports `save_local` and `load_local` so you can reuse a saved index instead of recomputing it.

The supplied documents do not identify why this behaves differently under Django or explain the specific timing messages, so they are not enough to diagnose the root cause. Check the Django process's traceback and runtime environment, and confirm whether embedding completes when run there. index each time the Django process starts, FAISS supports `save_local` and `load_local` so you can reuse a saved index instead of recomputing it.

The supplied documents do not identify why this behaves differently under Django or explain the specific timing messages, so they are not enough to diagnose the root cause. Check the Django process's traceback and runtime environment, and confirm whether embedding completes when run there.

**Explanation**

They say quite different things.

Gold answer: The person reports that switching from FAISS to Chroma fixed their problem. They don't know why it worked, and they admit it doesn't make sense to them. It's a workaround, not an explanation.

Generated answer: This is a diagnostic response that doesn't recommend switching to Chroma at all. It argues that:

- FAISS probably isn't the culprit, since FAISS.from_documents embeds the documents first, and the slow part is likely the LlamaCppEmbeddings step.
- You should time embed_documents separately from index construction to confirm where the delay is.
- Setting verbose=False only silences the logging; it won't speed anything up.
- If the index is rebuilt every time Django starts, save_local and load_local let you reuse a saved index.
- It can't determine why things behave differently under Django, and suggests checking the traceback and runtime environment.

---

**3) Query**

query_id: 77045559

from langchain.document_loaders import TextLoader

Create the TextLoader object using the file path

Loader = tl('data.txt')

I want to use a langchain with a string instead of a txt file, is this possible?
def get_response(query):
    #print(query)
    result = index.query(query)
    result = str(result)  

**Gold answer**

Although your question doesn't provide enough information about what you want to achieve; consider that the data for your string must come from somewhere (a PDF file, a URL, a text file, and HTML, a YouTube video etc.).
Having said that, I'll assume that you want to perform a similarity search query on the texts you loaded to retrieve the most relevant texts and output a string. Try this:
from langchain.document_loaders import TextLoader

Create the TextLoader object using the file path

Loader = tl('data.txt')

document = loader.load()

Here, document is a Document object (all LangChain loaders output this type of object). This Document object is a list, where each list item is a dictionary with two keys: page_content: which is a string, and metadata: which is another dictionary containing information about the document (source, page, URL, etc. they depend on the type of loader you used).
To extract only the text content of document, try this after loading the file:
text_string = document[0].page_content

Then you can use text_string for your downstream processing.
If you want to output the query's result as a string, keep in mind that LangChain retrievers give a Document object as output. Therefore, your function should look like this:
def get_response(query):
    #print(query)
    result = index.query(query)
    result_text = result[0].page_content

**Generated answer**

Yes. You can skip `TextLoader`, create a LangChain `Document` from the string, and pass it to your index-building flow:

```python
from langchain_core.documents import Document

documents = [Document(page_content="your text here")]
index = creator.from_documents(documents)  # creator is your configured VectorstoreIndexCreator
```

The index wrapper’s `.query(...)` method can then be used for queries. The supplied documents don’t show how your particular `index` is configured, so retain your existing index setup as appropriate.

**Explanation**

Key differences

- Starting point: the gold answer assumes the text lives in a file (or PDF, URL, etc.). the generated assumes you already hold the text as a string.
- Direction: The gold one goes mostly from document to string. The generated goes from string to document to index.
- Code quality: Gold answer's code has errors (Loader = tl('data.txt') then loader.load() has a capitalization mismatch and a wrong class name, and get_response never returns anything). The generated's snippet is cleaner, though it relies on a creator variable you'd need to define yourself.