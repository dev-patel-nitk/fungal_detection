import os

print("--- Current Folder Contents ---")
for item in os.listdir('.'):
    print(f"[{'DIR ' if os.path.isdir(item) else 'FILE'}] {item}")

print("\n--- Looking for 'fungal detection' ---")
found = False
for item in os.listdir('.'):
    if "fungal" in item.lower() and os.path.isdir(item):
        print(f"FOUND SIMILAR FOLDER: '{item}'")
        found = True
        # Check inside this folder
        try:
            subcontents = os.listdir(item)
            print(f"   Inside '{item}': {subcontents}")
            if 'dataset' in subcontents:
                print(f"      -> Found 'dataset' folder!")
                # Check inside dataset
                if os.path.isdir(os.path.join(item, 'dataset', 'train')):
                     print("      -> Found 'train' folder! (PATH IS CORRECT)")
                else:
                     print("      -> 'train' folder MISSING inside dataset")
            else:
                print(f"      -> 'dataset' folder MISSING. Found: {subcontents}")
        except:
            pass

if not found:
    print("ERROR: No folder with 'fungal' in the name found.")