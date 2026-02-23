import pandas as pd
from used_classes import DatasetFromCSV, engine
import functs

def main():
    """
    Main orchestration of the function mapper.
    """    
    # Load .csv-filesinto DataSetFromCSV objects and persists each to a seperate DB
    training_data = DatasetFromCSV("csv_s", "train.csv")
    training_db = training_data.to_database("training_db")
    ideal_data = DatasetFromCSV("csv_s", "ideal.csv")
    ideal_db = ideal_data.to_database("ideal_db")
    test_data = DatasetFromCSV("csv_s", "test.csv")
    test_db = test_data.to_database("test_db")

    # get saved_heads (headers of ideal functions), four_ideal_functions (the 4 desired functions) and max_deviation (the largest deviation for each of the 4 ideal functions)
    saved_heads = functs.findIdealFunctions(training_data, ideal_data)[0]
    four_ideal_functions = functs.findIdealFunctions(training_data, ideal_data)[1]
    max_deviaton = functs.findIdealFunctions(training_data, ideal_data)[2]

    # transform the maximum deviation from each set from list to dataframe:
    max_dev_df = pd.DataFrame([dict(max_deviaton)])

    # generate output from the four_ideal_functions and the test data and then generate the database for the final output
    output = functs.generateFinalOutput(
        four_ideal_functions, 
        test_data, 
        saved_heads, 
        max_dev_df
        )

    # creation of final database
    output_columns = [
        'X (test func)',
        'Y (test func)',
        'Delta Y (test func)', 
        'No. of ideal func'
    ]
    final_output_DB = output[output_columns].to_sql(
        'final_output_DB', 
        con=engine, 
        if_exists="replace", 
        index=False)

    # plotting of the ideal functions
    functs.showIdealFunctions(four_ideal_functions,saved_heads)

    # plotting of final functions with test data and deviations
    functs.showFinalFunctions(four_ideal_functions, saved_heads, output)

     # Bokeh visualizations
    functs.showFinalFunctions_bokeh(four_ideal_functions, saved_heads, output)

if __name__ == "__main__":
    """
    Main module for the exam program.
    Loads CSV data, persists it to SQLite, finds ideal functions,
    generates the final output as a database and plots the results 
    via matplotlib and bokeh.
    """
    main()



    
