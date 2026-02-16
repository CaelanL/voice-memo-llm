from openai import OpenAI

client = OpenAI()

response = client.responses.create(
    model='gpt-5.2',
    reasoning={'effort': 'medium'},
    instructions='You are helpful.',
    input='Say hi in 5 words.'
)

print('=== OUTPUT TEXT ===')
print(response.output_text)
print()
print('=== USAGE ===')
if hasattr(response, 'usage'):
    print(response.usage)
else:
    print('No usage attribute')
