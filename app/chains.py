import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv

load_dotenv()


class Chain:
    def __init__(self):
        self.llm = ChatGroq(
            temperature=0,
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name='llama-3.1-8b-instant'
        )

    def extract_jobs(self, cleaned_text):
        prompt_extract = PromptTemplate.from_template(
            """
            ### SCRAPED TEXT FROM WEBSITE:
            {page_data}
            ### INSTRUCTION:
            Extract the job postings and return JSON with keys: role, experience, skills, description.
            Only return valid JSON.
            """
        )

        # Combine prompt + LLM
        chain_extract = prompt_extract | self.llm
        res_message = chain_extract.invoke(input={"page_data": cleaned_text})

        # Ensure string content
        res_content = res_message.content if hasattr(res_message, "content") else str(res_message)

        # Parse JSON
        try:
            json_parser = JsonOutputParser()
            res = json_parser.parse(res_content)
        except OutputParserException:
            raise OutputParserException("Context too big. Unable to parse jobs")

        return res if isinstance(res, list) else [res]

    def write_email(self, job, links):
        prompt_email = PromptTemplate.from_template(
            """
            ### JOB DESCRIPTION:
            {job_description}
            
            ### INSTRUCTION:
            You are Chandeep Heenkenda, a fresh graduate from SLIIT (Sri Lanka Institute of Information Technology),
        BSc (Hons) in Information Technology specializing in Data Science. 
        Mention your internship experience as a Business Intelligence Analyst Intern at Wijeya Newspapers Ltd.:
            From the job description, extract the company name and role.
            Write a professional cold email including:
            - Subject line with role and company
            - Add the following project links as bullet points, with descriptive titles:
        {link_list}
            - Personalized greeting to hiring manager or recruiter
            Do not include any placeholder text like [Company Name]. Use extracted company and role info.
            Do NOT include any headings like '###' or '##', only the plain email text.
            the output should start directly with a greeting (e.g., Dear Hiring Manager) and include a subject line.
            Do NOT include role names, company names, or any extra headings above the subject line.
            ### EMAIL (NO PREAMBLE):
            """
        )
        normalized_links = []
        for l in links:
            if isinstance(l, dict) and 'links' in l:
                normalized_links.append(l['links'])
            elif isinstance(l, str):
                normalized_links.append(l)

        links_str = "\n".join([f"* {link}" for link in normalized_links]) if normalized_links else "No project links available"


        # Combine prompt + LLM
        chain_email = prompt_email | self.llm
        res_message = chain_email.invoke(input={"job_description": str(job), "link_list": links_str})

        res_content = res_message.content if hasattr(res_message, "content") else str(res_message)
        return res_content


