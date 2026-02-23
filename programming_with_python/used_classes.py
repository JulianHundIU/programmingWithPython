import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import sqlalchemy 

engine = sqlalchemy.create_engine("sqlite:///my_database.db")

class DatasetFromCSV:
    
    def __init__(self, path, filename):
        """__init__ for class DatasetFromCSV -> creates dataset from imported .csv-file
        Args:
            path (String): path of the .csv-file that should be imported and be turned into a dataset
            filename (String): name of the .csv-file that should be imported and be turned into a dataset
        """            
        self.path = path
        self.filename = filename
        self.dataSet = pd.read_csv(path+"/"+filename)
        self.columns = self.dataSet.columns

    def to_database(self, db_name):
        """ Function to turn the dataset into a database
        Args:
            db_name (String): Name of the database that will be created
        Returns:
            Database: Generated SQL Database
        """            
        db = self.dataSet.to_sql(db_name, con=engine, if_exists="replace", index=False)
        return db 

class BaseMatcher:
    def __init__(self,name):
        """Base form of the Matcher-Class
        Args:
            name (String): Name of the created Matcher
        """        
        self.name = name

class LeastSquareMatcher(BaseMatcher):
    def __init__(self, name):
        """ Initialization  for the LeastSquareMatcher (uses the init from the BaseMatcher)
        Args:
            name (String): Name of the created Matcher
        """        
        super().__init__( name)

    def calc_largest_single_deviation(self, yBase, yCheck):
        """ Calculates the largest deviation between two points (yBase and yCheck)
        Args:
            yBase (Dataframe): List of y-points of the base-dataframe 
            yCheck (Dataframe): List of  y-points of the reference-dataframe, where the deviation should be calculated from
        Returns:
            Integer: Returns the maximum deviation between the y-values of 2 dataframes
        """        
        maxDeviation = np.max((yBase - yCheck)**2)
        return maxDeviation
    
    def calc_deviation(self, yBase, yCheck):
        """ Calculates the average deviation between two points (yBase and yCheck)
        Args:
            yBase (Integer): List of y-points of the base-dataframe 
            yCheck (Integer): List of y-points of the reference-dataframe, where the deviation should be calculated from
        Returns:
            Integer: Returns the average deviation between the y-values of 2 dataframes
        """  
        deviation = np.sum((yBase - yCheck)**2)
        return round(deviation,4)

class DatasetError(Exception):
    """Custom exception raised for dataset-related issues."""
    pass

class MatcherError(Exception):
    """Custom exception raised for matching and deviation calculations."""
    pass