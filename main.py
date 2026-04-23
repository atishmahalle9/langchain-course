import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """
    Atish Mahalle
Full Stack Engineer | Cloud Solutions Architect | Technology Consultant
Professional Summary
A technology consultant with more than 10 years of experience in engineering scalable enterprise solutions, I've helped clients across the UK banking, insurance, and financial sectors transform through smart, cloud-native technologies.
I've led key initiatives for Lloyds General Insurance, PwC, and Cisco, delivering results through roles at Wipro, Infosys, and Zensar.
My technical toolkit includes React, Node.js, Python, AWS, Azure, and modern DevOps practices, supported by a strong foundation in Agile consulting and stakeholder engagement.
I thrive at the intersection of tech and business—designing solutions that are not only robust and secure but also aligned with long-term client goals.
Core Technical Expertise
Frontend Development
React.js, Redux, TypeScript, modern UI frameworks
Backend Engineering
Node.js, Python, scalable API design
Cloud Platforms
AWS, Azure, cloud-native solutions
AI & Innovation
Generative AI, NLP, intelligent systems
Current Role: Wipro
Full Stack Engineer | December 2022 - Present
01
Frontend Excellence
Developed and maintained frontend applications for General Insurance journeys using React.js, Redux, and TypeScript.
02
Cloud Architecture
Built secure, scalable cloud-native solutions leveraging AWS services and Azure DevOps pipelines.
03
Enterprise Collaboration
Collaborated with internal teams to ensure compliance with enterprise architecture and performance standards.
04
Production Support
Implemented monitoring and alerting systems with Dynatrace and Splunk for effective production support.
Infosys Experience
Programming Specialist | October 2019 - December 2022
As Lead Full-Stack JavaScript Developer at Infosys, I contributed to the British Petroleum and PwC projects by delivering robust, scalable applications using Node.js, React.js, Python, and AWS.
I focused on designing and deploying secure APIs, managing AWS infrastructure, implementing CI/CD pipelines, and driving frontend UI development to enhance efficiency and user experience, supporting BP's digital transformation initiatives.
Key Technologies
Node.js & React.js
Python development
AWS infrastructure
CI/CD pipelines
API security
Career Timeline
Wipro - Full Stack Engineer
December 2022 - Present | London, UK
Leading cloud-native solutions for General Insurance
Infosys - Programming Specialist
October 2019 - December 2022 | London, UK
Full-stack development for BP and PwC projects
Zensar Technologies - Software Developer
August 2017 - October 2019 | Pune, India
Enterprise software development and solutions
smartData Enterprises - Software Engineer
June 2015 - June 2017 | India
Big Data development and analytics
    """

    summary_template = """
    given the information {information} about a person i want you to create:
    1. a short summary
    2. 2 interesting fact about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=['information'], template= summary_template
    )

    # llm = ChatOpenAI(temperature=0, model="gpt-5")
    llm = ChatOllama(temperature=0, model="gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information":information})
    print(response.content, 'response')

if __name__ == "__main__":
    main()
