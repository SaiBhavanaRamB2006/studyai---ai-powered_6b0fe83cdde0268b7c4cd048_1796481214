from material_processor import LocalMaterialStore, process_and_store_material
from quiz_engine import LocalQuizResultStore, evaluate_and_store_quiz, generate_quiz
from study_generator import LocalFlashcardStore, generate_and_store_flashcards, generate_markdown_summary
from study_planner import LocalProgressStore, generate_seven_day_schedule, get_learning_progress

mat_store = LocalMaterialStore("data/materials.json")
deck_store = LocalFlashcardStore("data/flashcards.json")
quiz_store = LocalQuizResultStore("data/quiz_results.json")
prog_store = LocalProgressStore("data/progress.json")

sample_text = """
Operating system scheduling decides which ready process gets CPU time next.
First-Come, First-Served (FCFS) is non-preemptive and can suffer from the convoy effect.
Shortest Job First (SJF) minimizes average waiting time for a given set of burst times,
while Round Robin uses a fixed time quantum to provide fair time-sharing and responsiveness.
"""

# 1. Task 2.1: Upload/store text & check word count
mat = process_and_store_material(mat_store, raw_text=sample_text, title="CPU Scheduling")
print("Material saved:", mat["material_id"], "| Words:", mat["word_count"])

# 2. Task 2.2: Summary & Flashcards (requires GROQ_API_KEY)
summary = generate_markdown_summary(mat_store, mat["material_id"])
print("\n--- SUMMARY PREVIEW ---\n", summary["summary_markdown"][:400])

deck = generate_and_store_flashcards(mat_store, deck_store, mat["material_id"], num_cards=6)
print("Flashcards saved:", deck["deck_id"], "| Count:", deck["card_count"])

# 3. Task 2.3: Quiz generation & grading
quiz = generate_quiz(mat_store, mat["material_id"], num_questions=6)
print("Quiz generated:", quiz["quiz_id"], "| Questions:", quiz["question_count"])

sample_answers = {
    q["question_id"]: q["correct_answer"]
    for idx, q in enumerate(quiz["questions"])
    if idx % 2 == 0
}
attempt = evaluate_and_store_quiz(quiz, sample_answers, quiz_store)
print("Quiz score:", f"{attempt['score']}/{attempt['total_questions']} ({attempt['percentage']}%)")
print("Missed topics:", attempt["incorrect_topics"])

# 4. Task 2.4: Progress & 7-day schedule
prog_store.mark_task_completed("d1_t1", "Review CPU scheduling basics")
progress = get_learning_progress(quiz_store, prog_store, material_id=mat["material_id"])
print("Average score:", progress["average_score"], "| Weak topics:", progress["weak_topics"])

schedule = generate_seven_day_schedule(
    mat_store,
    quiz_store,
    prog_store,
    mat["material_id"],
    exam_date="2026-12-20",
    daily_minutes=60,
)
print("Schedule created:", schedule["schedule_id"], "| Days:", len(schedule["days"]))