import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np 
from used_classes import LeastSquareMatcher, DatasetError
from bokeh.plotting import figure, show, output_file
from bokeh.models import ColumnDataSource, Legend, LegendItem
from bokeh.palettes import Category10

def findIdealFunctions(baseDF, comparisonDF):
    """This function is used to find the ideal functions from 2 dataframes and the corresponding largest deviation between 2 functions

    Args:
        baseDF (DatasetFromCSV): Dataframe of the smaller dataframe - mapping of n functions (n is count of y values in dataframe)
        comparisonDF (DatasetFromCSV): Dataframe to pick the mapped functions from - ideally more y values than baseDF (in this particular usecase it's the ideal functions dataframe)

    Raises:
        Exception: Raised, if baseDF is not of type DataFrame
        Exception: Raised, if comparisonDF is not of type DataFrame

    Returns:
        saved_heads (list): Column names of the ideal functions, to use later on in filtering
        four_ideal_functions (pandas DataFrame): contains all rows of the found ideal functions (including x value)
        max_deviation (list of tuples): contains tuples of column name and max deviation for this column to it's corresponding baseDF column 
    """    
    try:
    # first check, if baseDF and comparisonDF are indeed dataframes, else this concept would not work
        if not isinstance(baseDF.dataSet, pd.DataFrame):
            raise DatasetError(f"baseDF.dataSet must be pandas DataFrame, got {type(baseDF.dataSet)} instead.")
        if not isinstance(comparisonDF.dataSet, pd.DataFrame):
            raise DatasetError(f"comparisonDF.dataSet must be pandas DataFrame, got {type(comparisonDF.dataSet)} instead.")
        # create a new instance of the LeastSquareMatcher to find the deviations between the 2 datasets
        new_ls_Matcher = LeastSquareMatcher("new_ls")
        saved_heads = []
        max_deviaton =[]
        print (baseDF)
        # iterate through the baseDF columns
        for column_head_training in baseDF.columns:
            # only look at y values, as x is sorted thus irrelevant
            if column_head_training != 'x': 
                # starting with a value of -1 -> deviation is always positive, so the program can check if it is below 0 for the starting point 
                smallest_deviation = -1
                # iterate through the comparisonDF columns to find a match between baseDF and comparisonDF (as the length of the baseDF dictates the lenght of the outputDF)
                for column_head_ideal in comparisonDF.columns:
                    if column_head_ideal != 'x':
                        solution = new_ls_Matcher.calc_deviation(comparisonDF.dataSet[column_head_ideal], baseDF.dataSet[column_head_training])
                        single_dev = float(round(new_ls_Matcher.calc_largest_single_deviation(comparisonDF.dataSet[column_head_ideal], baseDF.dataSet[column_head_training]),4)) # rounding and converting for better visuals
                        if solution < smallest_deviation or smallest_deviation < 0:
                            smallest_deviation = solution
                            max_single_deviation = single_dev # largest deviation between to y values for the same x value
                            saved_head = column_head_ideal
                saved_heads.append(saved_head) # add the header name to saved_heads, for easier filtering of the dataframe in later functions
                max_deviaton.append([saved_head, max_single_deviation])
        saved_heads.append('x') # added x for easier filtering
        saved_heads.sort()
        four_ideal_functions = comparisonDF.dataSet[saved_heads]
        saved_heads.pop(0) # pop after sort - filter x out again
        return saved_heads, four_ideal_functions, max_deviaton
    except DatasetError as exc:
        print(exc)
        raise

def generateFinalOutput(four_ideal_functions,test_data, saved_heads, max_dev_df):
    """Generates the final desired output in a dataframe with the following structure:
        X (Test func) | Y (Test Func) | Delta Y (Test Func) | no. of ideal func

    Args:
        four_ideal_functions (pandas DataFrame): contains the x value and the y values of the ideal functions found in findIdealFunctions
        test_data (pandas DataFrame): contains points, which should be mapped to the ideal functions 
        saved_heads (list): contains the header names of the ideal functions
        max_dev_df (pandas DataFrame): contains names and the maximum deviation for the corresponding function

    Raises:
        Exception: raised, if the saved_header list is empty, if for example there are no ideal functions

    Returns:
        out (pandas DataFrame): final output - combination of x, the test y values, the deviation for this value and the assigned ideal function
    """    
    ycols = [c for c in four_ideal_functions.columns if c != 'x']
    out = pd.merge_asof(
        test_data.dataSet.sort_values('x'),
        four_ideal_functions.sort_values('x')[['x'] + ycols],
        on='x',
        direction='nearest',
        tolerance=0.05   # if grid step is 0.1
    ).sort_index() # sorting and mapping of the values
    deviation_names =['x','y']
    try:
        if len(saved_heads)<= 0:
            raise DatasetError("Saved Headers is empty - can not proceed")
        for c in saved_heads:
            val = float(max_dev_df[c].iloc[0])
            threshhold = 2 * val # square root of 2 not needed, as we used the squared deviation for this
            deviation = (out['y']-out[c])**2 # squared deviation between the y and the ideal function 
            mask = deviation <= threshhold
            out[f'within_{c}'] = mask
            out[f'dev_{c}'] = deviation
            out[f'max_dev{c}'] = threshhold
    except DatasetError as exc:
        print(exc)
        raise

    # get all boolean values and "pretty print"
    bool_cols = [c for c in out.columns if c.startswith('within_')]
    ycols = [c.replace('within_','') for c in bool_cols]
    deviation_cols = [f'dev_{c}' for c in ycols]

    # mask out non-passing with nan, then pick smallest deviation
    deviation_masked = out[deviation_cols].where(out[bool_cols].to_numpy(),np.nan)
    out['Delta Y (test func)'] = deviation_masked.min(axis=1)
    out['No. of ideal func'] = deviation_masked.idxmin(axis=1).str.removeprefix('dev_')
    out.rename(columns= {'x':'X (test func)', 'y': 'Y (test func)'}, inplace=True)
    return out

def showIdealFunctions(four_ideal_functions, saved_heads):
    """Plots the ideal functions
    Args:
        four_ideal_functions (pandas DataFrame): contains the x and y values of the identified ideal functions
        saved_heads (list): contains the header names of the identified ideal functions for easier access
    Raises:
        Exception: Raised, if four_ideal_functions is not of type pandas DataFrame
    does not return anything - only shows the plot
    """    
    try:
        if not isinstance(four_ideal_functions, pd.DataFrame):
            raise ValueError(f"four_ideal_functions must be pandas DataFrame, got {type(four_ideal_functions)} instead.")
        four_ideal_functions.plot(x='x',y=saved_heads, figsize=(20,6))
        plt.xlabel('x')
        plt.ylabel('y values')
        plt.title('The four ideal functions')
        plt.legend(title='Y columns')
        plt.grid(True)
        plt.show()
    except ValueError as exc:
        print(f"Configuration error in generateFinalOutput: {exc}")
        raise

def showFinalFunctions(four_ideal_functions, saved_heads, output):
    """Plots the final result - all 4 ideal functions colorized, the mapped points also colorized, unmapped points in a neutral color and the deviation shown as a line
    Args:
        four_ideal_functions (pandas DataFrame): contains the x and y values of the identified ideal functions
        saved_heads (list): contains the header names of the identified ideal functions for easier access
        output (pandas DataFrame): contains the data of the final output
    Raises:
        Exception: Raised, if four_ideal_functions is not of type pandas DataFrame 
    does not return anything - only shows the plot and saves it as an image
    """    
    try:
        if not isinstance(four_ideal_functions, pd.DataFrame):
            raise ValueError(f"four_ideal_functions must be pandas DataFrame, " \
                             "got {type(four_ideal_functions)} instead.")
        # prepare ideal_functions 
        ideal_on_x = four_ideal_functions.set_index('x')
        fig, ax = plt.subplots(figsize=(20,10))
        # 1) plot ideal curves
        for col in saved_heads:
            ax.plot(four_ideal_functions['x'], four_ideal_functions[col], label=col, linewidth=1)

        # 2) scatter test points grouped by assigned curve and deviations

        for col in saved_heads:
            pts = output[output['No. of ideal func']==col]
            if pts.empty:
                continue

            ax.scatter(pts['X (test func)'], pts['Y (test func)'], s=20,alpha=0.9, 
                       label=f'{col} test pts', marker='o')
            x_i = pts['X (test func)'].to_numpy()
            y_i = pts['Y (test func)'].to_numpy()
            y_fit = np.interp(x_i,
                            four_ideal_functions['x'].to_numpy(),
                            four_ideal_functions[col].to_numpy())
            y_min = np.minimum(y_i,y_fit)
            y_max = np.maximum(y_i,y_fit)
            ax.vlines(x_i, ymin=y_min, ymax=y_max, linewidth=0.8, alpha=0.5)

        # 3) draw unassigned points neutrally and w/o deviation

        unassigned = output[output['No. of ideal func'].isna()]
        if not unassigned.empty:
            ax.scatter(unassigned['X (test func)'],unassigned['Y (test func)'], 
                       s=20, alpha=0.8, marker='x', label='unassigned')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title('Ideal functions with assigned test points and deviations')
        ax.grid(True, alpha=0.3)
        ax.legend(ncols=2, fontsize=9)
        plt.tight_layout()
        plt.savefig('plot.png')
        plt.show()
    except ValueError as exc:
        print(f"Configuration error in generateFinalOutput: {exc}")
        raise


# added a version of vizualization with bokeh
def showFinalFunctions_bokeh(four_ideal_functions, saved_heads, output, html_filename="final_output_bokeh.html"):
    """Plots the final result using Bokeh:
    - ideal functions as lines
    - mapped test points colorized by ideal function
    - unmapped points neutral
    - vertical segments showing deviation between test and ideal
    """
    if not isinstance(four_ideal_functions, pd.DataFrame):
        raise ValueError(
            f"four_ideal_functions must be a pandas DataFrame, got {type(four_ideal_functions)}"
        )
    if not isinstance(output, pd.DataFrame):
        raise ValueError(
            f"output must be a pandas DataFrame, got {type(output)}"
        )

    # Prepare Bokeh output file
    output_file(html_filename, title="Ideal functions with assigned " \
    "test points and deviations (Bokeh)")

    p = figure(
        title="Ideal functions with assigned test points and deviations",
        x_axis_label="x",
        y_axis_label="y",
        width=1000,
        height=600,
        tools="pan,wheel_zoom,box_zoom,reset,save,hover",
        tooltips=[
            ("x", "@x"),
            ("y", "@y"),
            ("ideal func", "@ideal_func"),
        ],
    )

    legend_items = []

    # Plot ideal curves
    x_vals = four_ideal_functions["x"].to_numpy()
    # use a color palette for the ideal functions
    palette = Category10[10]  # up to 10 different colors

    for i, col in enumerate(saved_heads):
        color = palette[i % len(palette)]
        y_vals = four_ideal_functions[col].to_numpy()

        src_line = ColumnDataSource(data=dict(
            x=x_vals,
            y=y_vals,
            ideal_func=[col] * len(x_vals),
        ))
        r_line = p.line(
            "x", "y",
            source=src_line,
            line_width=2,
            alpha=0.9,
            legend_label=col,
            line_color=color,
        )
        # (We also add them to legend via legend_label, so no need for LegendItem here)

    # Scatter test points grouped by assigned ideal function + deviation segments
    for i, col in enumerate(saved_heads):
        pts = output[output["No. of ideal func"] == col]
        if pts.empty:
            continue

        color = palette[i % len(palette)]

        # test points
        x_pts = pts["X (test func)"].to_numpy()
        y_pts = pts["Y (test func)"].to_numpy()

        # interpolate ideal y-values at test x positions
        y_fit = np.interp(
            x_pts,
            four_ideal_functions["x"].to_numpy(),
            four_ideal_functions[col].to_numpy(),
        )

        src_pts = ColumnDataSource(data=dict(
            x=x_pts,
            y=y_pts,
            ideal_func=[col] * len(x_pts),
        ))
        p.scatter(
            "x",
            "y",
            source=src_pts,
            size=7,
            alpha=0.9,
            legend_label=f"{col} test pts",
            color=color,
        )

        # deviation segments (vertical lines between test point and ideal curve)
        src_seg = ColumnDataSource(data=dict(
            x0=x_pts,
            y0=y_pts,
            x1=x_pts,
            y1=y_fit,
        ))
        p.segment(
            "x0", "y0", "x1", "y1",
            source=src_seg,
            line_width=1,
            alpha=0.5,
            color=color,
        )

    # 3) Unassigned points (if any)
    unassigned = output[output["No. of ideal func"].isna()]
    if not unassigned.empty:
        src_unassigned = ColumnDataSource(data=dict(
            x=unassigned["X (test func)"].to_numpy(),
            y=unassigned["Y (test func)"].to_numpy(),
            ideal_func=["unassigned"] * len(unassigned),
        ))
        p.scatter(
            "x",
            "y",
            marker='x',
            source=src_unassigned,
            size=8,
            alpha=0.8,
            legend_label="unassigned",
        )

    p.legend.click_policy = "hide"

    show(p)