## Examples

Here we show some examples good/bad examples for a set of queries.

For each query we show the gold answer and generated answer along side and explanation describing the differences.

## Good examples (Equivalent Answer)

**1) Query** 

query_id: 78171598


I want to get the holidays and it's date from LLM agent as a list of dictionary. Following is the code I have used
from langchain.agents import AgentType,initialize_agent,load_tools
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import ResponseSchema,StructuredOutputParser
from langchain_community.chat_models import ChatOpenAI
import os

tools=load_tools(["serpapi"])
llm=ChatOpenAI(model="gpt-4",temperature=0.0)

holiday=ResponseSchema(name="holiday",description="this is the name of the holiday")
date=ResponseSchema(name="holiday",description="this is the date of the holiday in datetime pattern, ex: 2024-01-01")

response_schema=[holiday, date]
output_parser=StructuredOutputParser.from_response_schemas(response_schema)
format_instruction=output_parser.get_format_instructions()
ts="""
You are an intelligent search master who can search internet using serpapi tool and retrieve the holidays in given country or region and  you should find holiday and date in datetime pattern
Take the input below delimited by tripe backticks and use it to search and analyse using serapi tool
input:```{input}```
{format_instruction}
"""

prompt=ChatPromptTemplate.from_template(ts)
fs=prompt.format_messages(input="holidays in Berlin in 2024",format_instruction=format_instruction)
agent=initialize_agent(tools,llm,agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,verbose=True, handle_parsing_errors=True)
response=agent.run(fs)
output=output_parser.parse(response)



 Entering new AgentExecutor chain...
The user wants to know the holidays in Berlin in 2024. I need to search for this information and present it in a specific JSON format. 
Action: Search
Action Input: holidays in Berlin in 2024
Observation: ["Berlin, Germany’s capital, dates to the 13th century. Reminders of the city's turbulent 20th-century history include its Holocaust memorial and the Berlin Wall's graffitied remains. Divided during the Cold War, its 18th-century Brandenburg Gate has become a symbol of reunification. The city's also known for its art scene and modern landmarks like the gold-colored, swoop-roofed Berliner Philharmonie, built in 1963. ― Google", 'Berlin type: Capital of Germany.', 'Berlin entity_type: cities, locations, travel, travel.', 'Berlin kgmid: /m/0156q.', 'Berlin place_id: ChIJAVkDPzdOqEcRcDteW0YgIQQ.', 'Berlin age: About 787 years.', 'Berlin founded: 1237.', 'Berlin population: 3.645 million (2019) Eurostat.', 'Berlin area_code: 030.', 'Berlin metro_population: 6,144,600.', 'Berlin mayor: Kai Wegner.', 'Berlin School Holidays & Public Holidays 2024 ; Labour Day, May 01, 2024 (Wednesday) ; Ascension Day, May 09, 2024 (Thursday) ; Whit Monday, May 20, 2024 (Monday).', 'Berlin Public Holidays 2024 ; 9 May, Thu, Ascension Day ; 20 May, Mon, Whit Monday ; 3 Oct, Thu, Day of German Unity ; 25 Dec, Wed, Christmas Day.', 'May 1, 2024 (Wednesday), Labour Day (May Day) ; May 9, 2024 (Thursday), Ascension Day ; May 20, 2024 (Monday), Whit Monday ; October 3, 2024 ( ...', "Public holidays in Berlin 2024. Public holiday, Date. New Year's Day, January 1, 2024 (Monday). International Women's Day, March 8, 2024 (Friday).", "On this page you can find the calendar of all 2024 public holidays for Berlin, Germany. New Year's DayMonday January 01, 2024. Mon January 01, 2024.", 'List of Holidays in Berlin in 2024 ; Friday, Mar 29, Good Friday ; Monday, Apr 01, Easter Monday ; Wednesday, May 01, Labour Day ; Thursday, May 09, Ascension Day ...', "Monday 1 January 2024, New Year's Day. Friday, 08 March 2024, International Women's Day / Internationaler Frauentag***. Friday, 29 March 2024, Good Friday.", 'In Berlin, the public holidays for 2024 are as follows: 1. May 1, Wednesday - Labour Day [[1](https://publicholidays.de/berlin/2024-dates/)] ...', 'The list of Berlin (Germany) public holidays in 2024 is: ; May 20, Monday, Whit Monday ; Oct 3, Thursday, German Unity Day.', "9th of November, Observance, Berlin. Nov 9, Saturday, Fall of the Berlin Wall, Observance. Nov 11, Monday, St. Martin's Day, Observance, Christian. Nov 17 ..."]
Thought:I have found the information about the holidays in Berlin in 2024. Now I need to format this information into the requested JSON format. 
Final Answer: 
```json
{
    "holiday": "New Year's Day",
    "date": "2024-01-01",
    "holiday": "International Women's Day",
    "date": "2024-03-08",
    "holiday": "Good Friday",
    "date": "2024-03-29",
    "holiday": "Labour Day",
    "date": "2024-05-01",
    "holiday": "Ascension Day",
    "date": "2024-05-09",
    "holiday": "Whit Monday",
    "date": "2024-05-20",
    "holiday": "Day of German Unity",
    "date": "2024-10-03",
    "holiday": "Christmas Day",
    "date": "2024-12-25"
}
```

but the output I get is only one {'holiday': 'Christmas Day', 'date': '2024-12-25'}
I want to get all the holidays and and dates.


**gold answer**

You'll need to use the JsonOutputParser or the PydanticOutputParser for more complex JSON outputs.
Example output:
{
    "holidays": [
        { "name": "New Year's Day", "date": "2024-01-01" },
        { "name": "International Women's Day", "date": "2024-03-08" }
    ]
}

JsonOutputParser
from typing import List

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field


class Holiday(BaseModel):
    name: str = Field(description="name of holiday")
    date: str = Field(description="date of holiday")

class Holidays(BaseModel):
    holidays: List[Holiday] = Field(description="list of holidays")

 configure output parser in chain or call parse()
output_parser = JsonOutputParser(pydantic_object=Holidays)

PydanticOutputParser
The implementation for the PydanticOutputParser looks similar to the JsonOutputParser. See LangChain's example documentation.
References

JsonOutputParser (LangChain)
PydanticOutputParser (LangChain)

**generated answer**

You’re defining two scalar fields, not a collection of holiday records. Both `ResponseSchema` entries are also named `"holiday"`—the date schema should not reuse that name. `StructuredOutputParser` parses the response as a dictionary keyed by the schema names, so it cannot represent repeated `holiday`/`date` pairs as separate records. Define one top-level list containing objects instead, for example with a Pydantic schema:

```python
from typing import List
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Holiday(BaseModel):
    holiday: str = Field(description="Name of the holiday")
    date: str = Field(description="Date in YYYY-MM-DD format")

class HolidayList(BaseModel):
    holidays: List[Holiday]

output_parser = PydanticOutputParser(pydantic_object=HolidayList)
format_instruction = output_parser.get_format_instructions()
```

Put `format_instruction` in the prompt that generates the final answer, then parse that final answer. The parsed result will have a `holidays` list, with each item containing its own `holiday` and `date` fields. The supplied context explains this list-of-objects schema and parser pattern, but does not show how to attach it specifically to your legacy `initialize_agent` setup.

**Explanation**

- Same diagnosis. A flat set of fields, like the two ResponseSchema entries, can only describe one record. StructuredOutputParser returns a dict keyed by schema name, so it can't hold repeated holiday/date pairs.
- Same fix. Define a nested Pydantic schema: an item model (Holiday) and a wrapper model (Holidays or HolidayList) with a List[Holiday] field. This produces the target shape, {"holidays": [{...}, {...}]}.
- Same usage pattern. Build an output parser from that schema, put its format instructions in the prompt, and parse the model's final output.

---

**2) Query** 

query_id: 76813867

I have the following code:
chat_history = []
embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(chunks, embeddings)
qa = ConversationalRetrievalChain.from_llm(OpenAI(temperature=0.1), db.as_retriever())
result = qa({"question": "What is stack overflow", "chat_history": chat_history})

The code creates embeddings, creates a FAISS in-memory vector db with some text that I have in chunks array, then it creates a ConversationalRetrievalChain, followed by asking a question.
Based on what I understand from ConversationalRetrievalChain, when asked a question, it will first query the FAISS vector db, then, if it can't find anything matching, it will go to OpenAI to answer that question.  (is my understanding correct?)
How can I detect if it actually called OpenAI to get the answer or it was able to get it from the in-memory vector DB? The result object contains question, chat_history and answer properties and nothing else.

**gold answer**

"Based on what I understand from ConversationalRetrievalChain, when asked a question, it will first query the FAISS vector db, then, if it can't find anything matching, it will go to OpenAI to answer that question."
This part is not correct. Each time ConversationalRetrievalChain receives your query in conversation, it will rephrase the question, and retrieves documents from your vector store(It is FAISS in your case), and returns answers generated by LLMs(It is OpenAI in your case). Meaning that ConversationalRetrievalChain is the conversation version of RetrievalQA.

**generated answer**

Not quite: FAISS retrieves relevant documents; it does not answer the question. `ConversationalRetrievalChain` passes the retrieved documents to the LLM to produce the answer. With your empty `chat_history`, it skips the question-rephrasing LLM step and proceeds to retrieval, then answer generation. Unless you configure `response_if_no_docs_found`, the answer chain still runs even if retrieval returns no documents.

To inspect what FAISS retrieved, enable source documents:

```python
qa = ConversationalRetrievalChain.from_llm(
    OpenAI(temperature=0.1),
    db.as_retriever(),
    return_source_documents=True,
)
result = qa({"question": "What is stack overflow", "chat_history": []})
print(result["source_documents"])
```

A non-empty `source_documents` list shows what was retrieved; it does not mean the answer came directly from FAISS. In this chain’s normal configuration, the LLM generates the answer from the retrieved documents (or from an empty set).

**Explanation**

They both reject the "FAISS first, OpenAI as fallback" model and replace it with "always retrieve, then always generate with the LLM."

---
**3) Query** 

query_id: 77352103

I want to parallelize RetrievalQA with asyncio but I am unable to figure out how.
This is how my code works serially:
import langchain
from langchain.chat_models import ChatOpenAI
from langchain import PromptTemplate, LLMChain
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.schema.vectorstore import VectorStoreRetriever
import asyncio
import nest_asyncio

retriever = VectorStoreRetriever(vectorstore=FAISS(...))

chat = ChatOpenAI(model="gpt-3.5-turbo-16k", temperature=0.7)

qa_chain = RetrievalQA.from_llm(chat, retriever= retriever
                                                 #,memory=memory
                                                 , return_source_documents=True
                                                 )

queries = ['query1', 'query2', 'query3']
data_to_append = []

for query in queries :

    vectordbkwargs = {"search_distance": 0.9}
    result = qa_chain({"query": query, "vectordbkwargs": vectordbkwargs})

    data_to_append.append({"Query": query, "Source_Documents": result["source_documents"], "Generated_Text": result["result"]})


Here was my attempt to parallelize it with asyncio but RetrievalQA doesn't seem to work async:
import langchain
from langchain.chat_models import ChatOpenAI
from langchain import PromptTemplate, LLMChain
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.schema.vectorstore import VectorStoreRetriever
import asyncio
import nest_asyncio

retriever = VectorStoreRetriever(vectorstore=FAISS(...))

chat = ChatOpenAI(model="gpt-3.5-turbo-16k", temperature=0.7)


qa_chain = RetrievalQA.from_llm(chat, retriever= retriever
                                                 , return_source_documents=True
                                                 )

queries = ['query1', 'query2', 'query3']
data_to_append = []



async def process_query(query):

        vectordbkwargs = {"search_distance": 0.9}
        result = await qa_chain({"query": query, "vectordbkwargs": vectordbkwargs})
        data_to_append.append({"Query": query, "Source_Documents": result["source_documents"], "Generated_Text": result["result"]})


async def main():

    tasks = []

    for query in queries: # Iterate all rows
        task = process_query(query)
        tasks.append(task)

    await asyncio.gather(*tasks)

if __name__ == "__main__":
    nest_asyncio.apply()
    asyncio.run(main())

Any help would be greatly appreciated.



**Gold answer**

To make it work async, the solution I found was to use RetrievalQA._acall instead of just using RetrievalQA.
Here is a sample code snippet which has only one minor change:
import langchain
from langchain.chat_models import ChatOpenAI
from langchain import PromptTemplate, LLMChain
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.schema.vectorstore import VectorStoreRetriever
import asyncio
import nest_asyncio

retriever = VectorStoreRetriever(vectorstore=FAISS(...))

chat = ChatOpenAI(model="gpt-3.5-turbo-16k", temperature=0.7)


qa_chain = RetrievalQA.from_llm(chat, retriever= retriever
                                                 , return_source_documents=True
                                                 )

queries = ['query1', 'query2', 'query3']
data_to_append = []



async def process_query(query):

        vectordbkwargs = {"search_distance": 0.9}
        # Change qa_chain to qa_chain._acall
        result = await qa_chain._acall({'query': query, "vectordbkwargs": vectordbkwargs})
        data_to_append.append({"Query": query, "Source_Documents": result["source_documents"], "Generated_Text": result["result"]})


async def main():

    tasks = []

    for query in queries: # Iterate all rows
        task = process_query(query)
        tasks.append(task)

    await asyncio.gather(*tasks)

if __name__ == "__main__":
    nest_asyncio.apply()
    asyncio.run(main())


**Generated answer**

`RetrievalQA` has an async path; call `ainvoke()` rather than awaiting the synchronous `qa_chain(...)` call. Gather each query’s coroutine and collect the returned results:

```python
async def process_query(query):
    result = await qa_chain.ainvoke({"query": query})
    return {
        "Query": query,
        "Source_Documents": result["source_documents"],
        "Generated_Text": result["result"],
    }

async def main():
    results = await asyncio.gather(
        *(process_query(query) for query in queries)
    )
    data_to_append.extend(results)

if __name__ == "__main__":
    asyncio.run(main())
```

The chain’s async implementation awaits the retriever and document-combination chain, and `ainvoke()` is the retriever’s asynchronous entry point. Also, `RetrievalQA` retrieves using the `query` input; its retrieval method does not pass your extra `vectordbkwargs` through. Configure the search options on the retriever instead, using the options supported by your vector-store integration. `RetrievalQA` is deprecated; the docs recommend `create_retrieval_chain` for new code.


**Explanation**

They solve the same problem of making the sync-looking chain call non-blocking.

Both end up running the chain's async implementation. ainvoke() is the public wrapper that eventually calls _acall(), so the underlying work is the same: await the retriever, then await the document-combination (LLM) step. Both use asyncio.gather so the queries run concurrently instead of one after another.

---

## Bad examples (Not Equivalent Answer)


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

They fix different components of the same pipeline.

- Gold: fixes the embeddings (OpenAIEmbeddings). It's a version-dependent guess: try engine=..., or else openai_api_type='azure'.
- Generated: fixes the LLM (llm=OpenAI() in RetrievalQA). The cause is clear: engine="test_chat" is just an unused variable, and OpenAI() is the non-Azure class. The fix is to use AzureOpenAI (or the chat variant) with a completion/chat deployment name, not the embedding one.

---

## Bad examples (Somewhat Equivalent Answer)


**1) Query**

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

Yes. You can create a LangChain `Document` from a string instead of loading a file, then pass it into your existing indexing flow:

```python
from langchain_core.documents import Document

documents = [Document(page_content="Your text here")]
# Pass documents to your existing index-building step.
```
`TextLoader` is for reading a file; `Document` holds the text in `page_content`.

**Explanation**

They go in opposite directions

- Gold goes from a file to a string. It loads data.txt with TextLoader, then pulls the text out with document[0].page_content. It then drifts into a retriever and similarity search that returns a string.
- Generated goes from a string to a LangChain Document. You wrap your text in Document(page_content=...) so you can skip the file and feed it into your existing indexing flow.


---

**2) Query**

query_id: 78153954

I am trying to create a AI chatbot backend with langchain and fastAPI. I've managed to generate an output based on a user query. The bot embeds a context hardcoded.
However the response I got includes everything (the query, the full template as well as the actual bot's answer). Is there any way to get the bot's answer as answer ?
Thank you
template = """
You are Bot, a AI bot to help user of my portfolio if they need to. Always be thankfull with the user from showing interest to my portfolio.
Depending on user's question you need to point them to the right section of the portfolio. 
If they want to contact me they can use the contact form or visit one of my social media via the links

My name is John Doe and this is my personal portfolio where I display my interests:
    - chess with my chess.com stats
    - running with my strava stats result
    - some pictures showing my accomplishments and my passion for travels and mountains
    - a contact form to reach me out
    - links to my different social media (facebook, linkedin, github, chess.com and strava)

User query : {question}
Bot's answer :"""

app = FastAPI()

@app.post("/conversation")
async def read_conversation(query:str):

    repo_id = "mistralai/Mistral-7B-Instruct-v0.2"

    llm1 = HuggingFaceHub(
    repo_id=repo_id, 
    model_kwargs={"temperature" : 0.7}
    )

    prompt = PromptTemplate(
        input_variables=["question"], template=template
    )
    chain = LLMChain(llm=llm1, prompt=prompt)
    response = chain.invoke({"question":query})

    return {"response" : response}


**Gold answer**

There's no guarantee that the LLM will return the expected response. In your case, this means without repeating the original prompt. However, there are a couple things that you can try that may improve your results.
System Prompt
Move the template instructions to a system prompt. This sets the context for how the LLM should respond. In a chat context, the LLM shouldn't repeat the system prompt instructions. It should just respond in a conversational manner. Example:
from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.chat_models.huggingface import ChatHuggingFace


sys_template = """
You are Bot, a AI bot to help user of my portfolio if they need to. Always be thankfull with the user from showing interest to my portfolio.
Depending on user's question you need to point them to the right section of the portfolio. 
If they want to contact me they can use the contact form or visit one of my social media via the links

My name is John Doe and this is my personal portfolio where I display my interests:
    - chess with my chess.com stats
    - running with my strava stats result
    - some pictures showing my accomplishments and my passion for travels and mountains
    - a contact form to reach me out
    - links to my different social media (facebook, linkedin, github, chess.com and strava)"""

app = FastAPI()


@app.post("/conversation")
async def read_conversation(query: str):

    repo_id = "mistralai/Mistral-7B-Instruct-v0.2"

    llm1 = HuggingFaceHub(
        repo_id=repo_id, 
        model_kwargs={"temperature" : 0.7}
    )
    chat_model = ChatHuggingFace(llm=llm1)

    chat_prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(sys_template),
        HumanMessagePromptTemplate.from_template("{question}"),
    ])

    chain = LLMChain(llm=chat_model, prompt=chat_prompt)
    response = chain.invoke({"question": query})

    return {"response": response}

Temperature
Adjust the temperature. Lowering the temperature to 0 will make the LLM response as deterministic as possible.
References

Hugging Face (LangChain)



**Generated answer**

Yes. `LLMChain` uses `text` as its output key. Extract that value from `invoke()` and return it, rather than returning the entire result dictionary:

```python
result = chain.invoke({"question": query})
return {"response": result["text"]}
```

Alternatively, `chain.predict(question=query)` returns the completion as a string, which you can return directly:

```python
answer = chain.predict(question=query)
return {"response": answer}
```

This selects the chain’s output field; if the model itself has generated the prompt/template as part of that text, the supplied context doesn’t specify how to prevent or remove that behavior.

**Explanation**

They answer different problems.

- Gold assumes the model is echoing the prompt. Its fix is behavioral: put the instructions in a system message and lower the temperature. It still returns the whole response dict, so it ignores the output format.
- Generated assumes the issue is the returned dictionary. LLMChain.invoke() returns a dict with the inputs plus a text key, so it extracts result["text"]. It explicitly says it can't fix the model repeating the prompt.