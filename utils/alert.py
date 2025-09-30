import winsound

def check_safety(detections):
    labels = [d['label'] for d in detections]
    helmet_ok = "helmet" in labels
    vest_ok = "vest" in labels
    return helmet_ok,vest_ok

def alert_if_missing(helmet_ok,vest_ok):
    if not helmet_ok or not vest_ok:
        print("Safety Alert: Missing equipment!")
        try:
            winsound.Beep(100,300)
        except:
            pass