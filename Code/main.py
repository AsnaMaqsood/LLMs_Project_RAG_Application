from src.inference import generate_answer, get_assistant


def main():
    print("=" * 70)
    print("BANKING ASSISTANT CHATBOT")
    print("=" * 70)
    print("\nLoading model... Please wait...\n")

    try:
        get_assistant()
    except Exception as e:
        print(f"✗ Error loading model: {str(e)}")
        print("Please check your setup and try again.")
        return

    print("\nWelcome to the Banking Assistant! I'm here to help you with")
    print("any questions about NUST Bank services.\n")
    print("Type 'exit' to quit the program.\n")
    print("-" * 70)

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() == "exit":
                print("\nThank you for using Banking Assistant. Goodbye!")
                break

            if not user_input:
                print("Please enter a question.")
                continue

            print("\nAssistant: ", end="", flush=True)
            response = generate_answer(user_input)
            print(response)
            print("-" * 70)

        except KeyboardInterrupt:
            print("\n\nProgram interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")
            print("Please try again.")


if __name__ == "__main__":
    main()
