#!/usr/bin/env python3
"""Progress tracker for Anthropic Cookbook implementation"""

import json
import os
from datetime import datetime
from pathlib import Path

class ProgressTracker:
    def __init__(self):
        self.progress_file = Path("progress.json")
        self.load_progress()
    
    def load_progress(self):
        if self.progress_file.exists():
            with open(self.progress_file) as f:
                self.progress = json.load(f)
        else:
            self.progress = self.initialize_progress()
    
    def initialize_progress(self):
        return {
            "start_date": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "notebooks_completed": 0,
            "total_notebooks": 48,
            "scripts_completed": 0,
            "total_scripts": 25,
            "sections": {
                "skills": {"completed": 0, "total": 5},
                "tool_use": {"completed": 0, "total": 8},
                "third_party": {"completed": 0, "total": 11},
                "multimodal": {"completed": 0, "total": 5},
                "misc": {"completed": 0, "total": 15},
                "patterns": {"completed": 0, "total": 3},
                "extended_thinking": {"completed": 0, "total": 2},
                "finetuning": {"completed": 0, "total": 1}
            },
            "completed_items": []
        }
    
    def mark_complete(self, section, item_name):
        self.progress["sections"][section]["completed"] += 1
        self.progress["notebooks_completed"] += 1
        self.progress["completed_items"].append({
            "section": section,
            "item": item_name,
            "completed_at": datetime.now().isoformat()
        })
        self.progress["last_updated"] = datetime.now().isoformat()
        self.save_progress()
    
    def save_progress(self):
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def get_summary(self):
        total_completed = self.progress["notebooks_completed"] + self.progress["scripts_completed"]
        total_items = self.progress["total_notebooks"] + self.progress["total_scripts"]
        percentage = (total_completed / total_items) * 100 if total_items > 0 else 0
        
        print(f"📊 Anthropic Cookbook Implementation Progress")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"Overall: {total_completed}/{total_items} ({percentage:.1f}%)")
        print(f"Notebooks: {self.progress['notebooks_completed']}/{self.progress['total_notebooks']}")
        print(f"Scripts: {self.progress['scripts_completed']}/{self.progress['total_scripts']}")
        print(f"\n📁 Section Progress:")
        for section, data in self.progress["sections"].items():
            section_pct = (data["completed"] / data["total"]) * 100 if data["total"] > 0 else 0
            print(f"  {section}: {data['completed']}/{data['total']} ({section_pct:.1f}%)")

if __name__ == "__main__":
    tracker = ProgressTracker()
    tracker.get_summary()
