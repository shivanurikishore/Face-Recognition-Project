import cv2
import face_recognition
import os

known_faces = []
known_names = []

# Main photo folder
main_folder = "known_faces"

# Load photos of all people
for person_name in os.listdir(main_folder):

    person_folder = os.path.join(main_folder, person_name)

    if not os.path.isdir(person_folder):
        continue

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        try:
            image = face_recognition.load_image_file(image_path)

            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:
                known_faces.append(encodings[0])
                known_names.append(person_name)

                print("Loaded:", person_name, image_name)

            else:
                print("No face found:", image_name)

        except Exception as e:
            print("Error:", image_name, e)

print("Total photos loaded:", len(known_faces))

# Open webcam
camera = cv2.VideoCapture(0)

while True:

    success, frame = camera.read()

    if not success:
        print("Camera not working")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)

    face_encodings = face_recognition.face_encodings(
        rgb_frame, face_locations
    )

    for face_encoding, face_location in zip(
        face_encodings, face_locations
    ):

        name = "Unknown Person"

        distances = face_recognition.face_distance(
            known_faces, face_encoding
        )

        if len(distances) > 0:

            best_match = distances.argmin()

            if distances[best_match] < 0.5:
                name = known_names[best_match]

        top, right, bottom, left = face_location

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Multiple Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
