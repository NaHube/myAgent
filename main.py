from myAgent import MyAgent


def main() -> None:
    agent = MyAgent()

    while True:
        user_input = input("<<input>>")
        if user_input.lower() in {"exit", "quit"}:
            break
        agent.chat(user_input)


if __name__ == "__main__":
    main()
