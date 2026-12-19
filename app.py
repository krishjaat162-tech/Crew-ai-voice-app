import os
from crewai import Agent, Task, Crew, Process

# Ensure your API key is set in the environment (e.g., GitHub Secrets or .env)
# os.environ["OPENAI_API_KEY"] = "your-api-key-here"

# 1. Trend Research Agent
trend_researcher = Agent(
    role="Trend Research Specialist",
    goal="Discover the most engaging and trending video topics for {topic}.",
    backstory=(
        "You are an expert digital trend analyst who tracks viral topics, "
        "audience interests, and high-performing content angles."
    ),
    verbose=True,
    allow_delegation=False,
)

# 2. Scriptwriter Agent
scriptwriter = Agent(
    role="Video Scriptwriter",
    goal="Write a compelling, structured video script based on the trend research.",
    backstory=(
        "You are a creative scriptwriter specializing in short-form and "
        "long-form video scripts with strong hooks, clear pacing, and CTAs."
    ),
    verbose=True,
    allow_delegation=False,
)

# 3. Reviewer Agent
reviewer = Agent(
    role="Content Reviewer &amp; Quality Editor",
    goal="Review the script for clarity, accuracy, hook strength, and engagement.",
    backstory=(
        "You are a strict senior editor who refines scripts to remove fluff, "
        "improve tone, and ensure the content is ready for production."
    ),
    verbose=True,
    allow_delegation=False,
)

# 4. Voiceover &amp; Editor Agent
voiceover_editor = Agent(
    role="Voiceover &amp; Video Editor",
    goal="Prepare a production-ready voiceover script and scene-by-scene editing plan.",
    backstory=(
        "You are a skilled video producer who translates reviewed scripts into "
        "voiceover cues, B-roll suggestions, captions, and visual transitions."
    ),
    verbose=True,
    allow_delegation=False,
)

# 5. Scheduler Agent
scheduler = Agent(
    role="Content Scheduler &amp; Publisher",
    goal="Create an optimal publishing schedule, title, description, tags, and checklist.",
    backstory=(
        "You are a social media strategist who maximizes reach by planning "
        "posting times, SEO metadata, and final publishing steps."
    ),
    verbose=True,
    allow_delegation=False,
)

# --- Tasks ---

research_task = Task(
    description=(
        "Research current trending topics and viral angles related to '{topic}'. "
        "List the top 3 content ideas with target audience and why they will perform well."
    ),
    expected_output="A structured report of the top 3 trending video ideas with key talking points.",
    agent=trend_researcher,
)

script_task = Task(
    description=(
        "Pick the strongest idea from the trend research and write a complete video script. "
        "Include a strong 3-second hook, main body points, and a clear call to action."
    ),
    expected_output="A complete, engaging video script with hook, body, and CTA.",
    agent=scriptwriter,
    context=[research_task],
)

review_task = Task(
    description=(
        "Review the drafted video script for flow, clarity, factual accuracy, and audience retention. "
        "Provide the polished final version of the script."
    ),
    expected_output="A refined, production-ready final script with brief quality notes.",
    agent=reviewer,
    context=[script_task],
)

voiceover_task = Task(
    description=(
        "Using the reviewed script, create a voiceover cue sheet and a scene-by-scene editing plan. "
        "Specify pacing, tone, on-screen captions, B-roll visuals, and background music mood."
    ),
    expected_output="A detailed voiceover and video editing blueprint ready for production.",
    agent=voiceover_editor,
    context=[review_task],
)

schedule_task = Task(
    description=(
        "Prepare the publishing package: 3 SEO-friendly title options, video description, "
        "relevant hashtags/tags, best posting time recommendation, and a final upload checklist."
    ),
    expected_output="A complete publishing schedule and metadata package.",
    agent=scheduler,
    context=[voiceover_task],
)

# --- Crew ---

video_automation_crew = Crew(
    agents=[
        trend_researcher,
        scriptwriter,
        reviewer,
        voiceover_editor,
        scheduler,
    ],
    tasks=[
        research_task,
        script_task,
        review_task,
        voiceover_task,
        schedule_task,
    ],
    process=Process.sequential,
    verbose=True,
)


def main():
    topic = os.getenv("VIDEO_TOPIC", "Daily AI and Tech Productivity Tips")
    print(f"Starting 5-agent CrewAI workflow for topic: {topic}")
    result = video_automation_crew.kickoff(inputs={"topic": topic})
    print("\n=== WORKFLOW OUTPUT ===")
    print(result)


if __name__ == "__main__":
    main()
