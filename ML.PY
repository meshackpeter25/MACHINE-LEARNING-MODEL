import pandas  as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


data ={
    'study_hours': [2, 4, 6, 8, 3, 5, 7, 9, 1, 10],
    'attendance': [70, 75, 82, 90, 72, 80, 88, 95, 68, 98],
    'past_score': [55, 62, 70, 82, 58, 68, 76, 88, 50, 92],
    'final_score': [58, 65, 74, 86, 60, 70, 80, 91, 52, 96],
}
df = pd.DataFrame(data)

x= df[['study_hours', 'attendance', 'past_score']]
y = df['final_score']

x_train,  x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model= LinearRegression()
model.fit(x_train, y_train)

new_student = pd.DataFrame(
    [[6.5, 85, 75]], columns=['study_hours', 'attendance', 'past_score']

)

predicted_score= model.predict(new_student)

print(f'Predicted final exam score: {predicted_score[0]:.2f}')