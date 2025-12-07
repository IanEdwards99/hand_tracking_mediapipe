import cv2
import mediapipe as mp
import math
import pygame
import os

# Initialize Pygame Mixer
pygame.mixer.init()

# Load Sounds
sounds = {}
sound_files = {
    1: 'kick',
    2: 'snare',
    3: 'hihat',
    4: 'clap',
    5: 'crash',
    6: 'duck',
    7: 'sad_trumpet',
    8: 'crickets',
    9: 'hooray',
    10: 'goat'
}

for k, v in sound_files.items():
    path = f'sounds/{v}.wav'
    if os.path.exists(path):
        sounds[k] = pygame.mixer.Sound(path)
    else:
        print(f"Warning: {path} not found.")

last_finger_count = -1

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

def is_finger_up(landmarks, tip_idx, pip_idx, is_thumb=False, is_right_hand=True):
    # For thumb, checking X coordinate implies checking if it's "sticking out"
    # Logic depends on whether hand is facing front or back, but X check is distinct from Y check
    if is_thumb:
        # Simple heuristic: Thumb tip is to the left/right of the knuckle depending on hand side
        if is_right_hand:
            return landmarks[tip_idx].x < landmarks[pip_idx].x - 0.02
        else:
            return landmarks[tip_idx].x > landmarks[pip_idx].x + 0.02
    else:
        # For other fingers, Tip Y < Pip Y (remember Y increases downwards)
        return landmarks[tip_idx].y < landmarks[pip_idx].y

while True:
    success, img = cap.read()
    if not success:
        break
    
    # Flip image horizontally for mirror effect (easier for user interaction)
    img = cv2.flip(img, 1)
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    results = hands.process(img_rgb)
    
    total_fingers = 0
    hands_list = [] # Store custom objects or dictionaries for the T-shape check

    if results.multi_hand_landmarks:
        for hand_idx, hand_lms in enumerate(results.multi_hand_landmarks):
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # Identify which hand (Left or Right) from multi_handedness
            # Note: After flip, 'Left' label implies user's left hand (on left side of screen)
            # MediaPipe's label is based on the original image before flip, so we must be careful.
            # Usually: 
            # Original: Right Hand -> Label: "Right"
            # Flipped: Right Hand appears on Right side of screen (mirror).
            
            label = results.multi_handedness[hand_idx].classification[0].label
            
            # --- Count Fingers ---
            # Landmark indices:
            # Thumb: 4 (Tip), 2 (MCP/Base) - using 3 (IP) or 2 depending on logic
            # Index: 8 (Tip), 6 (PIP)
            # Middle: 12 (Tip), 10 (PIP)
            # Ring: 16 (Tip), 14 (PIP)
            # Pinky: 20 (Tip), 18 (PIP)
            
            lm_list = hand_lms.landmark
            fingers_up = []
            
            # Thumb (logic varies by hand side)
            is_right = (label == "Right")
            fingers_up.append(is_finger_up(lm_list, 4, 3, is_thumb=True, is_right_hand=is_right))
            
            # 4 Fingers
            fingers_up.append(is_finger_up(lm_list, 8, 6))
            fingers_up.append(is_finger_up(lm_list, 12, 10))
            fingers_up.append(is_finger_up(lm_list, 16, 14))
            fingers_up.append(is_finger_up(lm_list, 20, 18))
            
            count = fingers_up.count(True)
            total_fingers += count
            
            # Store data for T-shape check
            # Save the bounding box or key points
            h, w, c = img.shape
            cx, cy = int(lm_list[9].x * w), int(lm_list[9].y * h) # Center of palm (roughly)
            hands_list.append({
                'label': label,
                'center': (cx, cy),
                'bbox': (min([l.x for l in lm_list]), min([l.y for l in lm_list]), max([l.x for l in lm_list]), max([l.y for l in lm_list])),
                'landmarks': lm_list
            })
            
            # Display number near hand
            cv2.putText(img, str(count), (cx - 20, cy), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)

    # --- Play Sound on Change ---
    # Only trigger if count changed
    if total_fingers != last_finger_count:
        if 1 <= total_fingers <= 10:
            sound_key = total_fingers
            if sound_key in sounds:
                sounds[sound_key].play()
        last_finger_count = total_fingers

    # --- T-SHAPE Detection ---
    if len(hands_list) == 2:
        h1 = hands_list[0]
        h2 = hands_list[1]
        
        # Check orientation of both hands
        # Horizontal hand: Width > Height (approx)
        # Vertical hand: Height > Width
        
        def get_orientation(h_obj):
            bbox = h_obj['bbox']
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            if width > height * 1.2: return "HORZ" # Hand is wider than tall
            if height > width * 1.2: return "VERT" # Hand is taller than wide
            return "AMBIGUOUS"

        o1 = get_orientation(h1)
        o2 = get_orientation(h2)
        
        # One Horz, One Vert?
        if (o1 == "HORZ" and o2 == "VERT") or (o1 == "VERT" and o2 == "HORZ"):
            # Determine which is top
            top = h1 if h1['center'][1] < h2['center'][1] else h2
            bottom = h2 if top == h1 else h1
            
            # Is top hand actually horizontal?
            # Is bottom hand actually vertical?
            if get_orientation(top) == "HORZ" and get_orientation(bottom) == "VERT":
                # Check proximity: 
                # Top hand Y (center) should be somewhat close to Bottom hand Top-Y (bbox min y)
                # Basically, is the horizontal hand resting on the vertical hand?
                
                # Get Bottom Hand Top-Tip (Index finger tip usually highest point in vertical hand)
                # Index Tip is index 8
                bot_tip_y = bottom['landmarks'][8].y
                top_cen_y = top['center'][1] / img.shape[0] # normalize back to 0-1
                
                # Distance Check
                if abs(bot_tip_y - top_cen_y) < 0.2: # Threshold
                    # CENTER PAUSE TEXT
                    cv2.rectangle(img, (200, 200), (1080, 520), (0, 0, 255), cv2.FILLED)
                    cv2.putText(img, "PAUSE", (260, 420), cv2.FONT_HERSHEY_DUPLEX, 8, (255, 255, 255), 10)

    # General display
    cv2.putText(img, f'Finger Count: {total_fingers}', (50, 50), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)

    cv2.imshow("Hand Tracking", img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
